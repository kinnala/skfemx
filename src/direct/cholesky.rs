//! Multifrontal supernodal Cholesky factorisation A = L L^T.

use super::kernels::{gemm_sub, Work};
use super::symbolic::{Symbolic, NONE};
use std::sync::Arc;

pub struct CholFactor {
    pub sym: Arc<Symbolic>,
    /// per supernode: dense (k + m) x k panel, column-major
    panels: Vec<Vec<f64>>,
}

/// Partial Cholesky of the leading k columns of an n-row matrix with leading dimension `ld` whose
/// trailing updates are restricted to the first `ncols` columns.
pub(crate) unsafe fn potrf_partial_ld(f: *mut f64, n: usize, k: usize, ld: usize, ncols: usize, w: &mut Work) -> Result<(), String> {
    const NB: usize = 48;
    let at = |i: usize, j: usize| f.add(i + j * ld);
    let mut b0 = 0;
    while b0 < k {
        let b1 = (b0 + NB).min(k);
        for j in b0..b1 {
            let d = *at(j, j);
            if !(d > 0.0) || !d.is_finite() {
                return Err("matrix is not positive definite".into());
            }
            let d = d.sqrt();
            *at(j, j) = d;
            let inv = 1.0 / d;
            for i in j + 1..b1 {
                *at(i, j) *= inv;
            }
            for c in j + 1..b1 {
                let l = *at(c, j);
                if l != 0.0 {
                    for i in c..b1 {
                        *at(i, c) -= *at(i, j) * l;
                    }
                }
            }
        }
        // rows below the block: X = B * Lbb^-T, in sub-blocks of 8 columns;
        // the coupling to earlier sub-blocks goes through gemm
        if b1 < n {
            let m = n - b1;
            const SB: usize = 8;
            let mut j0 = b0;
            while j0 < b1 {
                let j1 = (j0 + SB).min(b1);
                if j0 > b0 {
                    // X[:, j0..j1] -= X[:, b0..j0] * L[j0..j1, b0..j0]^T
                    gemm_sub(m, j1 - j0, j0 - b0, at(b1, b0), ld, at(j0, b0), ld, 1, at(b1, j0), ld, false, w);
                }
                for j in j0..j1 {
                    let xj = at(b1, j);
                    for p in j0..j {
                        let l = *at(j, p);
                        if l != 0.0 {
                            let xp = at(b1, p);
                            for i in 0..m {
                                *xj.add(i) -= *xp.add(i) * l;
                            }
                        }
                    }
                    let inv = 1.0 / *at(j, j);
                    for i in 0..m {
                        *xj.add(i) *= inv;
                    }
                }
                j0 = j1;
            }
            // trailing update (lower) of the remaining panel columns:
            // F[b1.., b1..ncols] -= X X[..ncols-b1]^T
            let x = at(b1, b0) as *const f64;
            if ncols > b1 {
                gemm_sub(m, ncols - b1, b1 - b0, x, ld, x, ld, 1, at(b1, b1), ld, true, w);
            }
        }
        b0 = b1;
    }
    Ok(())
}

/// Partial Cholesky of a front stored as panel P (nf x k) and update matrix
/// C (m x m, m = nf - k): factors the k columns of P and subtracts
/// P[k.., :] P[k.., :]^T from C.
pub(crate) unsafe fn potrf_split(p: *mut f64, nf: usize, k: usize, c: *mut f64, w: &mut Work) -> Result<(), String> {
    potrf_partial_ld(p, nf, k, nf, k, w)?;
    let m = nf - k;
    if m > 0 && k > 0 {
        let x = p.add(k) as *const f64;
        gemm_sub(m, m, k, x, nf, x, nf, 1, c, m, true, w);
    }
    Ok(())
}

impl CholFactor {
    pub fn factor(
        sym: Arc<Symbolic>,
        colptr: &[usize],
        rowidx: &[usize],
        vals: &[f64],
    ) -> Result<CholFactor, String> {
        let ns = sym.nsuper();
        let n = sym.n;
        let mut nchild = vec![0usize; ns];
        for s in 0..ns {
            if sym.sn_parent[s] != NONE {
                nchild[sym.sn_parent[s]] += 1;
            }
        }
        let mut lmap = vec![NONE; n];
        let mut stack: Vec<(Vec<f64>, usize)> = vec![]; // (update matrix, supernode)
        let mut panels = Vec::with_capacity(ns);
        let mut w = Work::default();
        for s in 0..ns {
            let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
            let k = l - f;
            let rows = &sym.sn_rows[s];
            let m = rows.len();
            let nf = k + m;
            for j in f..l {
                lmap[j] = j - f;
            }
            for (r, &i) in rows.iter().enumerate() {
                lmap[i] = k + r;
            }
            // the front is stored as a panel (nf x k) and an update matrix
            // (m x m), both column-major, so neither needs copying afterwards
            let mut pan = vec![0.0; nf * k];
            let mut cb = vec![0.0; m * m];
            for j in f..l {
                let v = sym.order[j];
                let cj = (j - f) * nf;
                for p in colptr[v]..colptr[v + 1] {
                    let i = sym.pos[rowidx[p]];
                    if i >= j {
                        pan[cj + lmap[i]] += vals[p];
                    }
                }
            }
            for _ in 0..nchild[s] {
                let (ccb, c) = stack.pop().expect("assembly tree");
                let crow = &sym.sn_rows[c];
                let mc = crow.len();
                for jj in 0..mc {
                    let lj = lmap[crow[jj]];
                    let src = &ccb[jj * mc..(jj + 1) * mc];
                    if lj < k {
                        let dst = &mut pan[lj * nf..(lj + 1) * nf];
                        for ii in jj..mc {
                            dst[lmap[crow[ii]]] += src[ii];
                        }
                    } else {
                        let dst = &mut cb[(lj - k) * m..(lj - k + 1) * m];
                        for ii in jj..mc {
                            dst[lmap[crow[ii]] - k] += src[ii];
                        }
                    }
                }
            }
            unsafe { potrf_split(pan.as_mut_ptr(), nf, k, cb.as_mut_ptr(), &mut w)? };
            panels.push(pan);
            if m > 0 && sym.sn_parent[s] != NONE {
                stack.push((cb, s));
            }
        }
        Ok(CholFactor { sym, panels })
    }

    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let sym = &self.sym;
        let n = sym.n;
        let mut y: Vec<f64> = (0..n).map(|p| b[sym.order[p]]).collect();
        let mut v = vec![];
        for s in 0..sym.nsuper() {
            let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
            let k = l - f;
            let rows = &sym.sn_rows[s];
            let nf = k + rows.len();
            let pan = &self.panels[s];
            v.clear();
            v.extend_from_slice(&y[f..l]);
            for j in 0..k {
                let x = v[j] / pan[j * nf + j];
                v[j] = x;
                for i in j + 1..k {
                    v[i] -= pan[j * nf + i] * x;
                }
            }
            y[f..l].copy_from_slice(&v[..k]);
            for j in 0..k {
                let x = v[j];
                if x != 0.0 {
                    let col = &pan[j * nf + k..(j + 1) * nf];
                    for (r, &i) in rows.iter().enumerate() {
                        y[i] -= col[r] * x;
                    }
                }
            }
        }
        for s in (0..sym.nsuper()).rev() {
            let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
            let k = l - f;
            let rows = &sym.sn_rows[s];
            let nf = k + rows.len();
            let pan = &self.panels[s];
            v.clear();
            v.extend_from_slice(&y[f..l]);
            for j in 0..k {
                let col = &pan[j * nf + k..(j + 1) * nf];
                let mut acc = 0.0;
                for (r, &i) in rows.iter().enumerate() {
                    acc += col[r] * y[i];
                }
                v[j] -= acc;
            }
            for j in (0..k).rev() {
                let mut x = v[j];
                for i in j + 1..k {
                    x -= pan[j * nf + i] * v[i];
                }
                v[j] = x / pan[j * nf + j];
            }
            y[f..l].copy_from_slice(&v[..k]);
        }
        let mut x = vec![0.0; n];
        for p in 0..n {
            x[sym.order[p]] = y[p];
        }
        x
    }
}
