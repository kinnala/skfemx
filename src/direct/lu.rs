//! Multifrontal LU factorisation P A Q = L U on the symmetric-structure
//! analysis, with threshold partial pivoting inside each front and delayed
//! pivots (a fully summed column without an acceptable pivot is passed to the
//! parent front, as in MUMPS). Ids below are elimination positions.

use super::kernels::{gemm_sub_par, Work};
use super::symbolic::{Symbolic, NONE};
use super::tree::{self, Fronts};
use std::cell::RefCell;
use std::sync::Arc;

thread_local! {
    /// row/column position -> local index of the current front (length n),
    /// borrowed only while a front is assembled (see cholesky::LMAP)
    static MAPS: RefCell<(Vec<usize>, Vec<usize>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// Relative pivot threshold: |pivot| >= U * max |column entry|.
const THRESHOLD: f64 = 0.01;
const NB: usize = 32;

struct Front {
    np: usize,
    nf: usize,
    rows: Vec<usize>,
    cols: Vec<usize>,
    /// nf x np: unit-lower L below the diagonal, U11 on and above it
    l: Vec<f64>,
    /// np x (nf - np), leading dimension np
    u: Vec<f64>,
}

pub struct LuFactor {
    sym: Arc<Symbolic>,
    fronts: Vec<Front>,
    pub delayed: usize,
}

struct Contribution {
    rows: Vec<usize>,
    cols: Vec<usize>,
    ndel: usize,
    m: Vec<f64>,
}

/// Partial LU of the first `kf` (fully summed) columns of an nf x nf front.
/// Returns the number of pivots; rows/cols are permuted alongside.
unsafe fn lu_partial(
    f: *mut f64,
    nf: usize,
    kf: usize,
    rows: &mut [usize],
    cols: &mut [usize],
    force: bool,
    w: &mut Work,
    par: bool,
) -> Result<usize, String> {
    let ld = nf;
    let at = |i: usize, j: usize| f.add(i + j * ld);
    let mut npiv = 0usize;
    let mut kend = kf;
    while npiv < kend {
        let b0 = npiv;
        let mut b1 = (b0 + NB).min(kend);
        while npiv < b1 {
            let p = npiv;
            // pivot search among the fully summed rows, threshold over all rows
            let col = at(0, p);
            let mut colmax = 0.0f64;
            for i in p..nf {
                colmax = colmax.max((*col.add(i)).abs());
            }
            let diag = (*col.add(p)).abs();
            let mut r = p;
            if !(diag >= THRESHOLD * colmax && diag > 0.0) {
                let mut best = 0.0f64;
                for i in p..kf {
                    let v = (*col.add(i)).abs();
                    if v > best {
                        best = v;
                        r = i;
                    }
                }
            }
            let piv = (*col.add(r)).abs();
            if piv > 0.0 && (piv >= THRESHOLD * colmax || force) {
                if r != p {
                    for j in 0..nf {
                        std::ptr::swap(at(p, j), at(r, j));
                    }
                    rows.swap(p, r);
                }
                let inv = 1.0 / *at(p, p);
                for i in p + 1..nf {
                    *at(i, p) *= inv;
                }
                // rank-1 update of the rest of the panel and of delayed columns
                for c in (p + 1..b1).chain(kend..kf) {
                    let u = *at(p, c);
                    if u != 0.0 {
                        let lc = at(0, p);
                        let cc = at(0, c);
                        for i in p + 1..nf {
                            *cc.add(i) -= *lc.add(i) * u;
                        }
                    }
                }
                npiv += 1;
            } else {
                if force {
                    return Err("matrix is singular".into());
                }
                // delay column p: swap in the last candidate column
                let q = kend - 1;
                if q != p {
                    if q >= b1 {
                        // bring column q up to date with this block's pivots
                        for t in b0..npiv {
                            let u = *at(t, q);
                            if u != 0.0 {
                                for i in t + 1..nf {
                                    *at(i, q) -= *at(i, t) * u;
                                }
                            }
                        }
                    }
                    for i in 0..nf {
                        std::ptr::swap(at(i, p), at(i, q));
                    }
                    cols.swap(p, q);
                }
                kend -= 1;
                b1 = b1.min(kend);
            }
        }
        // block update with pivots b0..npiv of the columns not in the panel
        let nb = npiv - b0;
        if nb > 0 {
            for (c0, c1) in [(b1, kend), (kf, nf)] {
                if c1 <= c0 {
                    continue;
                }
                for j in c0..c1 {
                    for t in b0..npiv {
                        let x = *at(t, j);
                        if x != 0.0 {
                            for i in t + 1..npiv {
                                *at(i, j) -= *at(i, t) * x;
                            }
                        }
                    }
                }
                if npiv < nf {
                    gemm_sub_par(nf - npiv, c1 - c0, nb, at(npiv, b0), ld, at(b0, c0), 1, ld, at(npiv, c0), ld, false, w, par);
                }
            }
        }
    }
    Ok(npiv)
}

/// The matrix A in both orientations: column-compressed (`colptr`,
/// `rowidx`, `vals`) for the lower parts of the fronts and row-compressed
/// (`rowptr`, `colidx`, `rvals`) for the upper parts.
struct Lu<'a> {
    pool: tree::BufPool,
    sym: &'a Symbolic,
    colptr: &'a [usize],
    rowidx: &'a [usize],
    vals: &'a [f64],
    rowptr: &'a [usize],
    colidx: &'a [usize],
    rvals: &'a [f64],
}

/// The other orientation of a compressed matrix (counting sort; the indices
/// within each output line come out sorted).
fn flip(n: usize, ptr: &[usize], idx: &[usize], vals: &[f64]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let nnz = ptr[n];
    let mut optr = vec![0usize; n + 1];
    for &i in &idx[..nnz] {
        optr[i + 1] += 1;
    }
    for i in 0..n {
        optr[i + 1] += optr[i];
    }
    let mut fill = optr[..n].to_vec();
    let mut oidx = vec![0usize; nnz];
    let mut ovals = vec![0.0; nnz];
    for j in 0..n {
        for p in ptr[j]..ptr[j + 1] {
            let i = idx[p];
            oidx[fill[i]] = j;
            ovals[fill[i]] = vals[p];
            fill[i] += 1;
        }
    }
    (optr, oidx, ovals)
}

impl Fronts for Lu<'_> {
    type Up = Contribution;
    /// the front's factors and its number of delayed pivots received
    type Out = (Front, usize);

    fn front(&self, s: usize, kids: Vec<Contribution>, w: &mut Work, par: bool) -> Result<(Self::Out, Option<Contribution>), String> {
        let sym = self.sym;
        let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
        let below = &sym.sn_rows[s];
        // delayed rows/columns of the children (in decreasing supernode order)
        let mut rows: Vec<usize> = vec![];
        let mut cols: Vec<usize> = vec![];
        for c in &kids {
            rows.extend_from_slice(&c.rows[..c.ndel]);
            cols.extend_from_slice(&c.cols[..c.ndel]);
        }
        let ndel = rows.len();
        rows.extend(f..l);
        cols.extend(f..l);
        let kf = rows.len();
        rows.extend_from_slice(below);
        cols.extend_from_slice(below);
        let nf = rows.len();
        let mut front = self.pool.zeros(nf * nf);
        // original entries: the lower part of each own column and the
        // strictly upper part of each own row, in elimination positions;
        // then the children's rows/columns translated to local indices
        let locs: Vec<(Vec<usize>, Vec<usize>)> = MAPS.with(|mp| {
            let mut mp = mp.borrow_mut();
            let (rmap, cmap) = &mut *mp;
            if rmap.len() < sym.n {
                rmap.resize(sym.n, NONE);
                cmap.resize(sym.n, NONE);
            }
            for (k, &r) in rows.iter().enumerate() {
                rmap[r] = k;
            }
            for (k, &c) in cols.iter().enumerate() {
                cmap[c] = k;
            }
            for j in f..l {
                let v = sym.order[j];
                let cj = cmap[j] * nf;
                for p in self.colptr[v]..self.colptr[v + 1] {
                    let i = sym.pos[self.rowidx[p]];
                    if i >= j {
                        front[cj + rmap[i]] += self.vals[p];
                    }
                }
                let rj = rmap[j];
                for p in self.rowptr[v]..self.rowptr[v + 1] {
                    let c = sym.pos[self.colidx[p]];
                    if c > j {
                        front[cmap[c] * nf + rj] += self.rvals[p];
                    }
                }
            }
            kids.iter()
                .map(|c| (c.rows.iter().map(|&r| rmap[r]).collect(), c.cols.iter().map(|&q| cmap[q]).collect()))
                .collect()
        });
        let ea: usize = kids.iter().map(|c| c.rows.len() * c.rows.len()).sum();
        // SAFETY: writes only front columns lo..hi; concurrent calls get
        // disjoint ranges
        let extend_add = |lo: usize, hi: usize, fr: *mut f64| unsafe {
            for (c, (lr, lc)) in kids.iter().zip(&locs) {
                let mc = lr.len();
                for jj in 0..mc {
                    let dc = lc[jj];
                    if dc < lo || dc >= hi {
                        continue;
                    }
                    let dst = fr.add(dc * nf);
                    let src = &c.m[jj * mc..(jj + 1) * mc];
                    for ii in 0..mc {
                        *dst.add(lr[ii]) += src[ii];
                    }
                }
            }
        };
        let fp = front.as_mut_ptr();
        if !(par && tree::par_columns(ea, nf, |lo, hi, p| extend_add(lo, hi, p.0), fp)) {
            extend_add(0, nf, fp);
        }
        for c in kids {
            self.pool.give(c.m);
        }
        let force = sym.sn_parent[s] == NONE;
        let np = unsafe { lu_partial(front.as_mut_ptr(), nf, kf, &mut rows, &mut cols, force, w, par)? };
        let mut lpan = tree::zeros_huge(nf * np);
        for q in 0..np {
            lpan[q * nf..(q + 1) * nf].copy_from_slice(&front[q * nf..(q + 1) * nf]);
        }
        let mut upan = tree::zeros_huge(np * (nf - np));
        for c in np..nf {
            upan[(c - np) * np..(c - np + 1) * np].copy_from_slice(&front[c * nf..c * nf + np]);
        }
        let up = if sym.sn_parent[s] != NONE && nf > np {
            let m = nf - np;
            let mut cb = self.pool.zeros(m * m);
            for jj in 0..m {
                let src = (np + jj) * nf + np;
                cb[jj * m..(jj + 1) * m].copy_from_slice(&front[src..src + m]);
            }
            Some(Contribution { rows: rows[np..].to_vec(), cols: cols[np..].to_vec(), ndel: kf - np, m: cb })
        } else {
            None
        };
        self.pool.give(front);
        Ok(((Front { np, nf, rows, cols, l: lpan, u: upan }, ndel), up))
    }
}

impl LuFactor {
    /// LU with threshold partial pivoting (rows of A) of the matrix given by
    /// its column-compressed arrays.
    pub fn factor(sym: Arc<Symbolic>, colptr: &[usize], rowidx: &[usize], vals: &[f64]) -> Result<LuFactor, String> {
        let (rowptr, colidx, rvals) = flip(sym.n, colptr, rowidx, vals);
        Self::factor_both(sym, colptr, rowidx, vals, &rowptr, &colidx, &rvals)
    }

    /// The same factorization of A, given by its row-compressed arrays (how
    /// `Csr` stores it): the column copy is built here instead of the row
    /// copy, so pivoting and results are those of `factor` on A.
    pub fn factor_csr(sym: Arc<Symbolic>, rowptr: &[usize], colidx: &[usize], rvals: &[f64]) -> Result<LuFactor, String> {
        let (colptr, rowidx, vals) = flip(sym.n, rowptr, colidx, rvals);
        Self::factor_both(sym, &colptr, &rowidx, &vals, rowptr, colidx, rvals)
    }

    fn factor_both(
        sym: Arc<Symbolic>,
        colptr: &[usize],
        rowidx: &[usize],
        vals: &[f64],
        rowptr: &[usize],
        colidx: &[usize],
        rvals: &[f64],
    ) -> Result<LuFactor, String> {
        let par = tree::par_alloc();
        let lu = Lu { pool: tree::BufPool::new(par), sym: &sym, colptr, rowidx, vals, rowptr, colidx, rvals };
        let outs = tree::run(&sym, &lu)?;
        let delayed = outs.iter().map(|o| o.1).sum();
        let fronts = outs.into_iter().map(|o| o.0).collect();
        Ok(LuFactor { sym, fronts, delayed })
    }

    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let sym = &self.sym;
        let n = sym.n;
        let mut y: Vec<f64> = (0..n).map(|p| b[sym.order[p]]).collect();
        let mut t = vec![];
        for fr in &self.fronts {
            let (np, nf) = (fr.np, fr.nf);
            t.clear();
            t.extend(fr.rows.iter().map(|&r| y[r]));
            for q in 0..np {
                let x = t[q];
                if x != 0.0 {
                    let col = &fr.l[q * nf..(q + 1) * nf];
                    for i in q + 1..nf {
                        t[i] -= col[i] * x;
                    }
                }
            }
            for (k, &r) in fr.rows.iter().enumerate() {
                y[r] = t[k];
            }
        }
        let mut z = vec![0.0; n];
        let mut s = vec![];
        for fr in self.fronts.iter().rev() {
            let (np, nf) = (fr.np, fr.nf);
            s.clear();
            s.extend(fr.rows[..np].iter().map(|&r| y[r]));
            for c in np..nf {
                let x = z[fr.cols[c]];
                if x != 0.0 {
                    let col = &fr.u[(c - np) * np..(c - np + 1) * np];
                    for q in 0..np {
                        s[q] -= col[q] * x;
                    }
                }
            }
            for q in (0..np).rev() {
                let x = s[q] / fr.l[q * nf + q];
                s[q] = x;
                if x != 0.0 {
                    let col = &fr.l[q * nf..q * nf + q];
                    for i in 0..q {
                        s[i] -= col[i] * x;
                    }
                }
            }
            for q in 0..np {
                z[fr.cols[q]] = s[q];
            }
        }
        let mut x = vec![0.0; n];
        for p in 0..n {
            x[sym.order[p]] = z[p];
        }
        x
    }
}

