//! Minimal compressed sparse row matrix plus skfemx's own direct solvers
//! (multifrontal LU and Cholesky in `crate::direct`).

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Number of symbolic analyses kept in `DIRECT_CACHE`.
const SYMBOLIC_CACHE_SIZE: usize = 8;
pub static SYMBOLIC_BUILT: AtomicUsize = AtomicUsize::new(0);
pub static SYMBOLIC_REUSED: AtomicUsize = AtomicUsize::new(0);
pub static NUMERIC_FACTORIZATIONS: AtomicUsize = AtomicUsize::new(0);

/// Symbolic analyses of skfemx's solvers, keyed by a fingerprint of the
/// sparsity pattern.
static DIRECT_CACHE: Mutex<Vec<((u64, usize, usize), std::sync::Arc<crate::direct::Symbolic>)>> = Mutex::new(Vec::new());

pub fn clear_symbolic_cache() {
    DIRECT_CACHE.lock().unwrap().clear();
    SYMBOLIC_BUILT.store(0, Ordering::Relaxed);
    SYMBOLIC_REUSED.store(0, Ordering::Relaxed);
    NUMERIC_FACTORIZATIONS.store(0, Ordering::Relaxed);
}

/// Rows per task in the row-parallel kernels (`matvec`, construction,
/// `submatrix`). Fixed, so results never depend on the thread count.
pub const ROW_BLOCK: usize = 4096;
/// Below this many stored entries the row kernels run serially: a parallel
/// pass would cost more than the work (about 0.1 ms).
const PAR_MIN_NNZ: usize = 1 << 17;

fn par_rows(nnz: usize) -> bool {
    nnz >= PAR_MIN_NNZ && crate::parallel_threads() > 1
}

/// Compressed sparse row matrix: the column indices of row `i` are
/// `colidx[rowptr[i]..rowptr[i + 1]]`, sorted, with the values alongside.
/// Explicit zeros are kept.
#[derive(Clone, Debug)]
pub struct Csr {
    pub nrows: usize,
    pub ncols: usize,
    pub rowptr: Vec<usize>,
    pub colidx: Vec<usize>,
    pub vals: Vec<f64>,
    /// the pattern is value-independent (assembled with `cache=True`), so
    /// solves may reuse the symbolic factorisation
    pub reuse: bool,
}

/// Concatenate per-chunk (row counts, column indices, values) into a matrix.
fn concat_rows(nrows: usize, ncols: usize, parts: Vec<(Vec<usize>, Vec<usize>, Vec<f64>)>, reuse: bool) -> Csr {
    let mut rowptr = Vec::with_capacity(nrows + 1);
    rowptr.push(0);
    for (cnt, _, _) in &parts {
        for &c in cnt {
            rowptr.push(rowptr.last().unwrap() + c);
        }
    }
    let nnz = *rowptr.last().unwrap();
    let mut colidx = Vec::with_capacity(nnz);
    let mut vals = Vec::with_capacity(nnz);
    for (_, c, v) in parts {
        colidx.extend_from_slice(&c);
        vals.extend_from_slice(&v);
    }
    Csr { nrows, ncols, rowptr, colidx, vals, reuse }
}

impl Csr {
    /// Build from (possibly duplicated) triplets; duplicates are summed in
    /// triplet order.
    pub fn from_triplets(nrows: usize, ncols: usize, rows: &[usize], cols: &[usize], vals: &[f64]) -> Csr {
        // counting sort by row (stable: triplet order within each row)
        let mut start = vec![0usize; nrows + 1];
        for &r in rows {
            start[r + 1] += 1;
        }
        for i in 0..nrows {
            start[i + 1] += start[i];
        }
        let mut pos = start.clone();
        let mut c = vec![0usize; rows.len()];
        let mut v = vec![0.0; rows.len()];
        for k in 0..rows.len() {
            let r = rows[k];
            c[pos[r]] = cols[k];
            v[pos[r]] = vals[k];
            pos[r] += 1;
        }
        drop(pos);
        // sort each row by (column, triplet order) and sum duplicates
        let nchunks = nrows.div_ceil(ROW_BLOCK);
        let parts = crate::partition::map_range(nchunks, par_rows(rows.len()), |b| {
            let (i0, i1) = (b * ROW_BLOCK, ((b + 1) * ROW_BLOCK).min(nrows));
            let mut cnt = Vec::with_capacity(i1 - i0);
            let mut oc = Vec::with_capacity(start[i1] - start[i0]);
            let mut ov = Vec::with_capacity(start[i1] - start[i0]);
            let mut keys: Vec<u128> = vec![];
            for i in i0..i1 {
                let (s, e) = (start[i], start[i + 1]);
                // (column << 64 | position): the shared u128 sort keeps
                // duplicates in triplet order
                keys.clear();
                keys.extend((s..e).map(|k| ((c[k] as u128) << 64) | k as u128));
                keys.sort_unstable();
                let n0 = oc.len();
                let mut last = usize::MAX;
                for &key in &keys {
                    let (col, k) = ((key >> 64) as usize, (key as u64) as usize);
                    if col == last {
                        *ov.last_mut().unwrap() += v[k];
                    } else {
                        oc.push(col);
                        ov.push(v[k]);
                        last = col;
                    }
                }
                cnt.push(oc.len() - n0);
            }
            (cnt, oc, ov)
        });
        concat_rows(nrows, ncols, parts, false)
    }

    pub fn nnz(&self) -> usize {
        self.vals.len()
    }

    pub fn triplets(&self) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let mut rows = Vec::with_capacity(self.nnz());
        for i in 0..self.nrows {
            rows.extend(std::iter::repeat(i).take(self.rowptr[i + 1] - self.rowptr[i]));
        }
        (rows, self.colidx.clone(), self.vals.clone())
    }

    pub fn add(&self, other: &Csr, alpha: f64, beta: f64) -> Result<Csr, String> {
        if self.nrows != other.nrows || self.ncols != other.ncols {
            return Err(format!(
                "shape mismatch: ({}, {}) vs ({}, {})",
                self.nrows, self.ncols, other.nrows, other.ncols
            ));
        }
        let (mut r1, mut c1, v1) = self.triplets();
        let (r2, c2, v2) = other.triplets();
        let mut v: Vec<f64> = v1.into_iter().map(|x| alpha * x).collect();
        r1.extend(r2);
        c1.extend(c2);
        v.extend(v2.into_iter().map(|x| beta * x));
        let mut m = Csr::from_triplets(self.nrows, self.ncols, &r1, &c1, &v);
        m.reuse = self.reuse && other.reuse;
        Ok(m)
    }

    pub fn scale(&self, a: f64) -> Csr {
        let mut m = self.clone();
        for v in &mut m.vals {
            *v *= a;
        }
        m
    }

    /// Transpose by counting sort; rows of the result come out sorted.
    pub fn transpose(&self) -> Csr {
        let nnz = self.nnz();
        let mut rowptr = vec![0usize; self.ncols + 1];
        for &j in &self.colidx {
            rowptr[j + 1] += 1;
        }
        for j in 0..self.ncols {
            rowptr[j + 1] += rowptr[j];
        }
        let mut fill = rowptr[..self.ncols].to_vec();
        let mut colidx = vec![0usize; nnz];
        let mut vals = vec![0.0; nnz];
        for i in 0..self.nrows {
            for k in self.rowptr[i]..self.rowptr[i + 1] {
                let j = self.colidx[k];
                colidx[fill[j]] = i;
                vals[fill[j]] = self.vals[k];
                fill[j] += 1;
            }
        }
        Csr { nrows: self.ncols, ncols: self.nrows, rowptr, colidx, vals, reuse: self.reuse }
    }

    /// Zero the rows `rows` and set their diagonal entries to `diag`
    /// (scikit-fem's `enforce`). The columns are kept, so a symmetric matrix
    /// becomes unsymmetric. Zeroed entries stay as explicit zeros; the
    /// pattern only changes if a row lacks its diagonal entry.
    pub fn enforce_rows(&self, rows: &[usize], diag: f64) -> Csr {
        let mut m = self.clone();
        let mut missing = vec![];
        for &i in rows {
            let (s, e) = (m.rowptr[i], m.rowptr[i + 1]);
            m.vals[s..e].fill(0.0);
            match m.colidx[s..e].binary_search(&i) {
                Ok(k) => m.vals[s + k] = diag,
                Err(_) => missing.push(i),
            }
        }
        if missing.is_empty() || diag == 0.0 {
            return m;
        }
        let (mut r, mut c, mut v) = m.triplets();
        for i in missing {
            r.push(i);
            c.push(i);
            v.push(diag);
        }
        Csr::from_triplets(m.nrows, m.ncols, &r, &c, &v)
    }

    /// Rows `rows` and columns `cols` (in the given orders).
    pub fn submatrix(&self, rows: &[usize], cols: &[usize]) -> Csr {
        let mut cmap = vec![usize::MAX; self.ncols];
        for (j, &c) in cols.iter().enumerate() {
            cmap[c] = j;
        }
        // increasing columns keep every row sorted (condensation)
        let monotone = cols.windows(2).all(|w| w[0] < w[1]);
        let nchunks = rows.len().div_ceil(ROW_BLOCK);
        let parts = crate::partition::map_range(nchunks, par_rows(self.nnz()), |b| {
            let (i0, i1) = (b * ROW_BLOCK, ((b + 1) * ROW_BLOCK).min(rows.len()));
            let (mut cnt, mut oc, mut ov) = (Vec::with_capacity(i1 - i0), vec![], vec![]);
            let mut e: Vec<(usize, f64)> = vec![];
            for &r in &rows[i0..i1] {
                let n0 = oc.len();
                if monotone {
                    for k in self.rowptr[r]..self.rowptr[r + 1] {
                        let j = cmap[self.colidx[k]];
                        if j != usize::MAX {
                            oc.push(j);
                            ov.push(self.vals[k]);
                        }
                    }
                } else {
                    e.clear();
                    e.extend((self.rowptr[r]..self.rowptr[r + 1]).filter_map(|k| {
                        let j = cmap[self.colidx[k]];
                        (j != usize::MAX).then(|| (j, self.vals[k]))
                    }));
                    e.sort_unstable_by_key(|x| x.0);
                    for &(j, x) in &e {
                        oc.push(j);
                        ov.push(x);
                    }
                }
                cnt.push(oc.len() - n0);
            }
            (cnt, oc, ov)
        });
        concat_rows(rows.len(), cols.len(), parts, self.reuse)
    }

    /// y = A x, row by row: every y[i] is one sequential sum, so the result
    /// is the same for any number of threads.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>, String> {
        if x.len() != self.ncols {
            return Err(format!("vector of length {} for a matrix with {} columns", x.len(), self.ncols));
        }
        let mut y = vec![0.0; self.nrows];
        self.matvec_into(x, &mut y);
        Ok(y)
    }

    /// `y = A x` into an existing vector (lengths checked by the caller).
    pub fn matvec_into(&self, x: &[f64], y: &mut [f64]) {
        let yp = crate::partition::SyncPtr(y.as_mut_ptr());
        let nb = self.nrows.div_ceil(ROW_BLOCK);
        crate::partition::for_each(nb, par_rows(self.nnz()), |b| {
            let (i0, i1) = (b * ROW_BLOCK, ((b + 1) * ROW_BLOCK).min(self.nrows));
            for i in i0..i1 {
                let mut acc = 0.0;
                for k in self.rowptr[i]..self.rowptr[i + 1] {
                    acc += self.vals[k] * x[self.colidx[k]];
                }
                // SAFETY: row blocks are disjoint
                unsafe { *yp.get().add(i) = acc };
            }
        });
    }

    /// Block matrix from a grid of optional blocks.
    pub fn bmat(blocks: &[Vec<Option<&Csr>>]) -> Result<Csr, String> {
        let nbr = blocks.len();
        let nbc = blocks.first().map(|r| r.len()).unwrap_or(0);
        let mut rsz = vec![None; nbr];
        let mut csz = vec![None; nbc];
        for (i, row) in blocks.iter().enumerate() {
            if row.len() != nbc {
                return Err("bmat: ragged block grid".into());
            }
            for (j, b) in row.iter().enumerate() {
                if let Some(b) = b {
                    for (slot, val, what) in [(&mut rsz[i], b.nrows, "rows"), (&mut csz[j], b.ncols, "cols")] {
                        match slot {
                            Some(s) if *s != val => return Err(format!("bmat: incompatible block {what}")),
                            _ => *slot = Some(val),
                        }
                    }
                }
            }
        }
        if rsz.iter().any(|s| s.is_none()) || csz.iter().any(|s| s.is_none()) {
            return Err("bmat: every block row and column needs at least one block".into());
        }
        let roff: Vec<usize> = rsz.iter().scan(0, |a, s| { let o = *a; *a += s.unwrap(); Some(o) }).collect();
        let coff: Vec<usize> = csz.iter().scan(0, |a, s| { let o = *a; *a += s.unwrap(); Some(o) }).collect();
        let (mut rr, mut cc, mut vv) = (vec![], vec![], vec![]);
        for (i, row) in blocks.iter().enumerate() {
            for (j, b) in row.iter().enumerate() {
                if let Some(b) = b {
                    let (r, c, v) = b.triplets();
                    rr.extend(r.into_iter().map(|x| x + roff[i]));
                    cc.extend(c.into_iter().map(|x| x + coff[j]));
                    vv.extend(v);
                }
            }
        }
        let nr = rsz.iter().map(|s| s.unwrap()).sum();
        let nc = csz.iter().map(|s| s.unwrap()).sum();
        let mut m = Csr::from_triplets(nr, nc, &rr, &cc, &vv);
        m.reuse = blocks.iter().flatten().all(|b| b.map_or(true, |b| b.reuse));
        Ok(m)
    }

    /// Numerical symmetry up to rounding: |a_ij - a_ji| <= 1e-12 max|a|.
    pub fn is_symmetric(&self) -> bool {
        if self.nrows != self.ncols {
            return false;
        }
        let amax = self.vals.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let tol = 1e-12 * amax;
        for i in 0..self.nrows {
            for k in self.rowptr[i]..self.rowptr[i + 1] {
                let j = self.colidx[k];
                if j <= i {
                    continue;
                }
                let row = &self.colidx[self.rowptr[j]..self.rowptr[j + 1]];
                let other = match row.binary_search(&i) {
                    Ok(p) => self.vals[self.rowptr[j] + p],
                    Err(_) => 0.0,
                };
                if (self.vals[k] - other).abs() > tol {
                    return false;
                }
            }
        }
        true
    }

    fn fingerprint(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.rowptr.hash(&mut h);
        self.colidx.hash(&mut h);
        h.finish()
    }

    /// Solve A x = b with skfemx's multifrontal solvers: "lu", "cholesky",
    /// or "auto" (Cholesky for symmetric matrices, LU otherwise or on failure).
    pub fn solve(&self, b: &[f64], method: &str) -> Result<Vec<f64>, String> {
        match method {
            "auto" => {
                // symmetric factorisation first (half the work of LU); LU if
                // the matrix is unsymmetric or not SPD
                if self.is_symmetric() {
                    match self.direct_solve(b, true) {
                        Err(e) if e.contains("positive definite") => self.direct_solve(b, false),
                        r => r,
                    }
                } else {
                    self.direct_solve(b, false)
                }
            }
            "lu" | "cholesky" => self.direct_solve(b, method == "cholesky"),
            m => Err(format!("unknown solver '{m}' (use 'auto', 'lu' or 'cholesky')")),
        }
    }

    /// skfemx's symbolic analysis depends only on the sparsity pattern, so it
    /// is cached by pattern fingerprint for every matrix (not only for
    /// `cache=True`): repeated solves with the same pattern skip the analysis.
    fn direct_symbolic(&self) -> std::sync::Arc<crate::direct::Symbolic> {
        use crate::direct::Symbolic;
        let key = (self.fingerprint(), self.nrows, self.nnz());
        {
            let c = DIRECT_CACHE.lock().unwrap();
            if let Some(e) = c.iter().find(|e| e.0 == key && e.1.n == self.nrows) {
                SYMBOLIC_REUSED.fetch_add(1, Ordering::Relaxed);
                return e.1.clone();
            }
        }
        SYMBOLIC_BUILT.fetch_add(1, Ordering::Relaxed);
        // the analysis works on the pattern of A + A^T: the CSR arrays of A
        // (= the CSC arrays of A^T) give the same graph as those of A
        let sym = std::sync::Arc::new(Symbolic::analyze(self.nrows, &self.rowptr, &self.colidx));
        let mut c = DIRECT_CACHE.lock().unwrap();
        if c.len() >= SYMBOLIC_CACHE_SIZE {
            c.remove(0);
        }
        c.push((key, sym.clone()));
        sym
    }

    /// A Cholesky factorization kept for repeated solves (`Basis.project`);
    /// the analysis comes from the symbolic cache.
    pub fn cholesky(&self) -> Result<crate::direct::CholFactor, String> {
        if self.nrows != self.ncols {
            return Err("cholesky: matrix must be square".into());
        }
        let sym = self.direct_symbolic();
        NUMERIC_FACTORIZATIONS.fetch_add(1, Ordering::Relaxed);
        crate::direct::CholFactor::factor(sym, &self.rowptr, &self.colidx, &self.vals)
    }

    /// An LU factorization kept for repeated solves (shift-invert
    /// eigenproblems); the analysis comes from the symbolic cache.
    pub fn lu(&self) -> Result<crate::direct::LuFactor, String> {
        if self.nrows != self.ncols {
            return Err("lu: matrix must be square".into());
        }
        let sym = self.direct_symbolic();
        NUMERIC_FACTORIZATIONS.fetch_add(1, Ordering::Relaxed);
        crate::direct::LuFactor::factor_csr(sym, &self.rowptr, &self.colidx, &self.vals)
    }

    fn direct_solve(&self, b: &[f64], chol: bool) -> Result<Vec<f64>, String> {
        if self.nrows != self.ncols {
            return Err("solve: matrix must be square".into());
        }
        if b.len() != self.nrows {
            return Err("solve: right-hand side has wrong length".into());
        }
        if self.nrows == 0 {
            // e.g. every DOF condensed out
            return Ok(vec![]);
        }
        let sym = self.direct_symbolic();
        NUMERIC_FACTORIZATIONS.fetch_add(1, Ordering::Relaxed);
        let x = if chol {
            // the CSR arrays of A are the CSC arrays of A^T, which equals A
            // (up to the rounding is_symmetric allows)
            crate::direct::CholFactor::factor(sym, &self.rowptr, &self.colidx, &self.vals)?.solve(b)
        } else {
            let f = crate::direct::LuFactor::factor_csr(sym, &self.rowptr, &self.colidx, &self.vals)?;
            self.refine(b, |r| f.solve(r))
        };
        if x.iter().any(|v| !v.is_finite()) {
            return Err("solve: solution contains non-finite values (singular matrix?)".into());
        }
        Ok(x)
    }

    /// Iterative refinement (at most 3 steps) until the residual is at rounding level.
    fn refine(&self, b: &[f64], solve: impl Fn(&[f64]) -> Vec<f64>) -> Vec<f64> {
        let mut x = solve(b);
        let bnorm = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let anorm = self.vals.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for _ in 0..3 {
            let ax = self.matvec(&x).unwrap();
            let r: Vec<f64> = b.iter().zip(&ax).map(|(b, a)| b - a).collect();
            let rn = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let xn = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if !(rn > 1e-14 * (anorm * xn + bnorm)) {
                break;
            }
            let d = solve(&r);
            for (xi, di) in x.iter_mut().zip(&d) {
                *xi += di;
            }
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An empty system (every DOF condensed out) solves and factors.
    #[test]
    fn empty_system() {
        let a = Csr::from_triplets(0, 0, &[], &[], &[]);
        for m in ["auto", "lu", "cholesky"] {
            assert!(a.solve(&[], m).unwrap().is_empty());
        }
        assert!(a.cholesky().unwrap().solve(&[]).is_empty());
        assert!(a.lu().unwrap().solve(&[]).is_empty());
    }
}
