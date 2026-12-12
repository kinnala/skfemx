//! Multifrontal LU factorisation P A Q = L U on the symmetric-structure
//! analysis, with threshold partial pivoting inside each front and delayed
//! pivots (a fully summed column without an acceptable pivot is passed to the
//! parent front, as in MUMPS). Ids below are elimination positions.

use super::kernels::{gemm_sub, Work};
use super::symbolic::{Symbolic, NONE};
use std::sync::Arc;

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
                    gemm_sub(nf - npiv, c1 - c0, nb, at(npiv, b0), ld, at(b0, c0), 1, ld, at(npiv, c0), ld, false, w);
                }
            }
        }
    }
    Ok(npiv)
}

impl LuFactor {
    pub fn factor(sym: Arc<Symbolic>, colptr: &[usize], rowidx: &[usize], vals: &[f64]) -> Result<LuFactor, String> {
        let n = sym.n;
        let ns = sym.nsuper();
        // CSR of A (rows), for the upper parts of the fronts
        let nnz = colptr[n];
        let mut rowptr = vec![0usize; n + 1];
        for &i in &rowidx[..nnz] {
            rowptr[i + 1] += 1;
        }
        for i in 0..n {
            rowptr[i + 1] += rowptr[i];
        }
        let mut fill = rowptr[..n].to_vec();
        let mut colidx = vec![0usize; nnz];
        let mut rvals = vec![0.0; nnz];
        for j in 0..n {
            for p in colptr[j]..colptr[j + 1] {
                let i = rowidx[p];
                colidx[fill[i]] = j;
                rvals[fill[i]] = vals[p];
                fill[i] += 1;
            }
        }
        let mut nchild = vec![0usize; ns];
        for s in 0..ns {
            if sym.sn_parent[s] != NONE {
                nchild[sym.sn_parent[s]] += 1;
            }
        }
        let mut rmap = vec![NONE; n];
        let mut cmap = vec![NONE; n];
        let mut stack: Vec<Contribution> = vec![];
        let mut fronts = Vec::with_capacity(ns);
        let mut front: Vec<f64> = vec![];
        let mut w = Work::default();
        let mut delayed_total = 0usize;
        for s in 0..ns {
            let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
            let below = &sym.sn_rows[s];
            let kids: Vec<Contribution> = (0..nchild[s]).map(|_| stack.pop().expect("assembly tree")).collect();
            let mut rows: Vec<usize> = vec![];
            let mut cols: Vec<usize> = vec![];
            for c in &kids {
                rows.extend_from_slice(&c.rows[..c.ndel]);
                cols.extend_from_slice(&c.cols[..c.ndel]);
            }
            delayed_total += rows.len();
            rows.extend(f..l);
            cols.extend(f..l);
            let kf = rows.len();
            rows.extend_from_slice(below);
            cols.extend_from_slice(below);
            let nf = rows.len();
            for (k, &r) in rows.iter().enumerate() {
                rmap[r] = k;
            }
            for (k, &c) in cols.iter().enumerate() {
                cmap[c] = k;
            }
            front.clear();
            front.resize(nf * nf, 0.0);
            // original entries: the lower part of each own column and the
            // strictly upper part of each own row, in elimination positions
            for j in f..l {
                let v = sym.order[j];
                let cj = cmap[j] * nf;
                for p in colptr[v]..colptr[v + 1] {
                    let i = sym.pos[rowidx[p]];
                    if i >= j {
                        front[cj + rmap[i]] += vals[p];
                    }
                }
                let rj = rmap[j];
                for p in rowptr[v]..rowptr[v + 1] {
                    let c = sym.pos[colidx[p]];
                    if c > j {
                        front[cmap[c] * nf + rj] += rvals[p];
                    }
                }
            }
            for c in &kids {
                let mc = c.rows.len();
                for jj in 0..mc {
                    let dst = cmap[c.cols[jj]] * nf;
                    let src = &c.m[jj * mc..(jj + 1) * mc];
                    for ii in 0..mc {
                        front[dst + rmap[c.rows[ii]]] += src[ii];
                    }
                }
            }
            drop(kids);
            let force = sym.sn_parent[s] == NONE;
            let np = unsafe { lu_partial(front.as_mut_ptr(), nf, kf, &mut rows, &mut cols, force, &mut w)? };
            let mut lpan = vec![0.0; nf * np];
            for q in 0..np {
                lpan[q * nf..(q + 1) * nf].copy_from_slice(&front[q * nf..(q + 1) * nf]);
            }
            let mut upan = vec![0.0; np * (nf - np)];
            for c in np..nf {
                upan[(c - np) * np..(c - np + 1) * np].copy_from_slice(&front[c * nf..c * nf + np]);
            }
            if sym.sn_parent[s] != NONE && nf > np {
                let m = nf - np;
                let mut cb = vec![0.0; m * m];
                for jj in 0..m {
                    let src = (np + jj) * nf + np;
                    cb[jj * m..(jj + 1) * m].copy_from_slice(&front[src..src + m]);
                }
                stack.push(Contribution { rows: rows[np..].to_vec(), cols: cols[np..].to_vec(), ndel: kf - np, m: cb });
            }
            fronts.push(Front { np, nf, rows, cols, l: lpan, u: upan });
        }
        Ok(LuFactor { sym, fronts, delayed: delayed_total })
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
