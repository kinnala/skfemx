//! Minimal compressed sparse column matrix plus faer-based direct solvers.

use faer::prelude::*;
use faer::sparse::linalg::solvers::{Llt, Lu, SymbolicLlt, SymbolicLu};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::Side;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Symbolic factorisations kept for matrices assembled with `cache=True`,
/// keyed by a fingerprint of the sparsity pattern.
enum Symbolic {
    Lu(SymbolicLu<usize>),
    Llt(SymbolicLlt<usize>),
}
struct SymEntry {
    key: (u64, usize, usize, bool),
    sym: Symbolic,
}
static SYMBOLIC_CACHE: Mutex<Vec<SymEntry>> = Mutex::new(Vec::new());
const SYMBOLIC_CACHE_SIZE: usize = 8;
pub static SYMBOLIC_BUILT: AtomicUsize = AtomicUsize::new(0);
pub static SYMBOLIC_REUSED: AtomicUsize = AtomicUsize::new(0);
pub static NUMERIC_FACTORIZATIONS: AtomicUsize = AtomicUsize::new(0);

/// Symbolic analyses of skfemx's own solvers, keyed like SYMBOLIC_CACHE.
static DIRECT_CACHE: Mutex<Vec<((u64, usize, usize), std::sync::Arc<crate::direct::Symbolic>)>> = Mutex::new(Vec::new());

pub fn clear_symbolic_cache() {
    SYMBOLIC_CACHE.lock().unwrap().clear();
    DIRECT_CACHE.lock().unwrap().clear();
    SYMBOLIC_BUILT.store(0, Ordering::Relaxed);
    SYMBOLIC_REUSED.store(0, Ordering::Relaxed);
    NUMERIC_FACTORIZATIONS.store(0, Ordering::Relaxed);
}

/// Sparsity pattern with the map from assembly order (triplets) to CSC
/// positions, so that repeated assemblies skip sorting.
#[derive(Debug)]
pub struct Pattern {
    pub nrows: usize,
    pub ncols: usize,
    pub colptr: Vec<usize>,
    pub rowidx: Vec<usize>,
    pub map: Vec<usize>,
}

impl Pattern {
    pub fn from_triplets(nrows: usize, ncols: usize, rows: &[usize], cols: &[usize]) -> Pattern {
        let n = rows.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by_key(|&k| (cols[k], rows[k]));
        let mut colptr = vec![0usize; ncols + 1];
        let mut rowidx = Vec::with_capacity(n);
        let mut map = vec![0usize; n];
        let mut last = (usize::MAX, usize::MAX);
        for &k in &order {
            let key = (cols[k], rows[k]);
            if key != last {
                rowidx.push(rows[k]);
                colptr[cols[k] + 1] += 1;
                last = key;
            }
            map[k] = rowidx.len() - 1;
        }
        for j in 0..ncols {
            colptr[j + 1] += colptr[j];
        }
        Pattern { nrows, ncols, colptr, rowidx, map }
    }

    /// Scatter triplet values (in the same assembly order) into a matrix.
    pub fn assemble(&self, vals: &[f64]) -> Option<Csc> {
        if vals.len() != self.map.len() {
            return None;
        }
        let mut v = vec![0.0; self.rowidx.len()];
        for (k, &x) in vals.iter().enumerate() {
            v[self.map[k]] += x;
        }
        Some(Csc {
            nrows: self.nrows,
            ncols: self.ncols,
            colptr: self.colptr.clone(),
            rowidx: self.rowidx.clone(),
            vals: v,
            reuse: true,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Csc {
    pub nrows: usize,
    pub ncols: usize,
    pub colptr: Vec<usize>,
    pub rowidx: Vec<usize>,
    pub vals: Vec<f64>,
    /// the pattern is value-independent (assembled with `cache=True`), so
    /// solves may reuse the symbolic factorisation
    pub reuse: bool,
}

impl Csc {
    /// Build from (possibly duplicated) triplets; duplicates are summed.
    pub fn from_triplets(nrows: usize, ncols: usize, rows: &[usize], cols: &[usize], vals: &[f64]) -> Csc {
        let mut count = vec![0usize; ncols + 1];
        for &c in cols {
            count[c + 1] += 1;
        }
        for j in 0..ncols {
            count[j + 1] += count[j];
        }
        let mut pos = count.clone();
        let mut r = vec![0usize; rows.len()];
        let mut v = vec![0.0; rows.len()];
        for k in 0..rows.len() {
            let c = cols[k];
            r[pos[c]] = rows[k];
            v[pos[c]] = vals[k];
            pos[c] += 1;
        }
        // sort each column by row and sum duplicates
        let mut colptr = vec![0usize; ncols + 1];
        let mut rowidx = Vec::with_capacity(rows.len());
        let mut out = Vec::with_capacity(rows.len());
        let mut perm: Vec<usize> = vec![];
        for j in 0..ncols {
            let (s, e) = (count[j], count[j + 1]);
            perm.clear();
            perm.extend(s..e);
            perm.sort_unstable_by_key(|&k| r[k]);
            let mut last = usize::MAX;
            for &k in &perm {
                if r[k] == last {
                    *out.last_mut().unwrap() += v[k];
                } else {
                    rowidx.push(r[k]);
                    out.push(v[k]);
                    last = r[k];
                }
            }
            colptr[j + 1] = rowidx.len();
        }
        Csc { nrows, ncols, colptr, rowidx, vals: out, reuse: false }
    }

    pub fn nnz(&self) -> usize {
        self.vals.len()
    }

    pub fn triplets(&self) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let mut rows = Vec::with_capacity(self.nnz());
        let mut cols = Vec::with_capacity(self.nnz());
        for j in 0..self.ncols {
            for k in self.colptr[j]..self.colptr[j + 1] {
                rows.push(self.rowidx[k]);
                cols.push(j);
            }
        }
        (rows, cols, self.vals.clone())
    }

    pub fn add(&self, other: &Csc, alpha: f64, beta: f64) -> Result<Csc, String> {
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
        let mut m = Csc::from_triplets(self.nrows, self.ncols, &r1, &c1, &v);
        m.reuse = self.reuse && other.reuse;
        Ok(m)
    }

    pub fn scale(&self, a: f64) -> Csc {
        let mut m = self.clone();
        for v in &mut m.vals {
            *v *= a;
        }
        m
    }

    pub fn transpose(&self) -> Csc {
        let (r, c, v) = self.triplets();
        let mut m = Csc::from_triplets(self.ncols, self.nrows, &c, &r, &v);
        m.reuse = self.reuse;
        m
    }

    pub fn submatrix(&self, rows: &[usize], cols: &[usize]) -> Csc {
        let mut rmap = vec![usize::MAX; self.nrows];
        for (i, &r) in rows.iter().enumerate() {
            rmap[r] = i;
        }
        let mut colptr = vec![0usize; cols.len() + 1];
        let mut rowidx = vec![];
        let mut vals = vec![];
        for (jj, &j) in cols.iter().enumerate() {
            let mut entries: Vec<(usize, f64)> = (self.colptr[j]..self.colptr[j + 1])
                .filter(|&k| rmap[self.rowidx[k]] != usize::MAX)
                .map(|k| (rmap[self.rowidx[k]], self.vals[k]))
                .collect();
            entries.sort_unstable_by_key(|e| e.0);
            for (r, v) in entries {
                rowidx.push(r);
                vals.push(v);
            }
            colptr[jj + 1] = rowidx.len();
        }
        Csc { nrows: rows.len(), ncols: cols.len(), colptr, rowidx, vals, reuse: self.reuse }
    }

    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>, String> {
        if x.len() != self.ncols {
            return Err(format!("vector of length {} for a matrix with {} columns", x.len(), self.ncols));
        }
        let mut y = vec![0.0; self.nrows];
        for j in 0..self.ncols {
            for k in self.colptr[j]..self.colptr[j + 1] {
                y[self.rowidx[k]] += self.vals[k] * x[j];
            }
        }
        Ok(y)
    }

    /// Block matrix from a grid of optional blocks.
    pub fn bmat(blocks: &[Vec<Option<&Csc>>]) -> Result<Csc, String> {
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
        let mut m = Csc::from_triplets(nr, nc, &rr, &cc, &vv);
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
        for j in 0..self.ncols {
            for k in self.colptr[j]..self.colptr[j + 1] {
                let i = self.rowidx[k];
                if i <= j {
                    continue;
                }
                let col = &self.rowidx[self.colptr[i]..self.colptr[i + 1]];
                let other = match col.binary_search(&j) {
                    Ok(p) => self.vals[self.colptr[i] + p],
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
        self.colptr.hash(&mut h);
        self.rowidx.hash(&mut h);
        h.finish()
    }

    /// Solve A x = b. "lu" and "cholesky" use skfemx's multifrontal solvers;
    /// "faer-lu" and "faer-cholesky" use faer.
    pub fn solve(&self, b: &[f64], method: &str) -> Result<Vec<f64>, String> {
        match method {
            "auto" => {
                // symmetric factorisation first (half the work of LU), as in
                // felupe-faer; LU if the matrix is unsymmetric or not SPD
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
            "faer-lu" => self.faer_solve(b, "lu"),
            "faer-cholesky" => self.faer_solve(b, "cholesky"),
            m => Err(format!("unknown solver '{m}' (use 'auto', 'lu', 'cholesky', 'faer-lu' or 'faer-cholesky')")),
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
        let sym = std::sync::Arc::new(Symbolic::analyze(self.nrows, &self.colptr, &self.rowidx));
        let mut c = DIRECT_CACHE.lock().unwrap();
        if c.len() >= SYMBOLIC_CACHE_SIZE {
            c.remove(0);
        }
        c.push((key, sym.clone()));
        sym
    }

    fn direct_solve(&self, b: &[f64], chol: bool) -> Result<Vec<f64>, String> {
        if self.nrows != self.ncols {
            return Err("solve: matrix must be square".into());
        }
        if b.len() != self.nrows {
            return Err("solve: right-hand side has wrong length".into());
        }
        let sym = self.direct_symbolic();
        NUMERIC_FACTORIZATIONS.fetch_add(1, Ordering::Relaxed);
        let x = if chol {
            crate::direct::CholFactor::factor(sym, &self.colptr, &self.rowidx, &self.vals)?.solve(b)
        } else {
            let f = crate::direct::LuFactor::factor(sym, &self.colptr, &self.rowidx, &self.vals)?;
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

    fn faer_solve(&self, b: &[f64], method: &str) -> Result<Vec<f64>, String> {
        if self.nrows != self.ncols {
            return Err("solve: matrix must be square".into());
        }
        if b.len() != self.nrows {
            return Err("solve: right-hand side has wrong length".into());
        }
        // borrow the CSC arrays directly: no re-sorting through triplets
        let sym = SymbolicSparseColMatRef::new_checked(self.nrows, self.ncols, &self.colptr, None, &self.rowidx);
        let a = SparseColMatRef::new(sym, &self.vals);
        let rhs = Col::<f64>::from_fn(b.len(), |i| b[i]);
        let chol = match method {
            "lu" => false,
            "cholesky" => true,
            m => return Err(format!("unknown solver '{m}' (use 'lu' or 'cholesky')")),
        };
        // symbolic factorisation: cached for value-independent patterns
        let key = (if self.reuse { self.fingerprint() } else { 0 }, self.nrows, self.nnz(), chol);
        let cached = if self.reuse {
            let cache = SYMBOLIC_CACHE.lock().unwrap();
            cache.iter().find(|e| e.key == key).map(|e| match &e.sym {
                Symbolic::Lu(s) => Symbolic::Lu(s.clone()),
                Symbolic::Llt(s) => Symbolic::Llt(s.clone()),
            })
        } else {
            None
        };
        let symbolic = match cached {
            Some(s) => {
                SYMBOLIC_REUSED.fetch_add(1, Ordering::Relaxed);
                s
            }
            None => {
                SYMBOLIC_BUILT.fetch_add(1, Ordering::Relaxed);
                let s = if chol {
                    Symbolic::Llt(SymbolicLlt::try_new(sym, Side::Lower).map_err(|e| format!("faer: {e:?}"))?)
                } else {
                    Symbolic::Lu(SymbolicLu::try_new(sym).map_err(|e| format!("faer: {e:?}"))?)
                };
                if self.reuse {
                    let mut cache = SYMBOLIC_CACHE.lock().unwrap();
                    if cache.len() >= SYMBOLIC_CACHE_SIZE {
                        cache.remove(0);
                    }
                    let copy = match &s {
                        Symbolic::Lu(x) => Symbolic::Lu(x.clone()),
                        Symbolic::Llt(x) => Symbolic::Llt(x.clone()),
                    };
                    cache.push(SymEntry { key, sym: copy });
                }
                s
            }
        };
        NUMERIC_FACTORIZATIONS.fetch_add(1, Ordering::Relaxed);
        let x = match symbolic {
            Symbolic::Lu(s) => Lu::try_new_with_symbolic(s, a).map_err(|e| format!("faer LU failed: {e:?}"))?.solve(&rhs),
            Symbolic::Llt(s) => Llt::try_new_with_symbolic(s, a, Side::Lower)
                .map_err(|e| format!("faer Cholesky failed (matrix not SPD?): {e:?}"))?
                .solve(&rhs),
        };
        let out: Vec<f64> = (0..b.len()).map(|i| x[i]).collect();
        if out.iter().any(|v| !v.is_finite()) {
            return Err("solve: solution contains non-finite values (singular matrix?)".into());
        }
        Ok(out)
    }
}
