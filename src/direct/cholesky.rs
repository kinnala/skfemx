//! Multifrontal supernodal Cholesky factorisation A = L L^T.

use super::kernels::{gemm_sub_par, gemm_sub_with, Work};
use super::symbolic::{Symbolic, NONE};
use super::tree::{self, Fronts};
use std::cell::RefCell;
use std::sync::Arc;

thread_local! {
    /// position -> local row of the current front (length n). Entries are
    /// written for every row of a front before they are read, so stale
    /// values from earlier fronts are harmless. Borrowed only while a front
    /// is assembled, never across a call that may run other rayon jobs.
    static LMAP: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

pub struct CholFactor {
    pub sym: Arc<Symbolic>,
    /// supernode s has the dense (k + m) x k panel, column-major
    panels: Panels,
}

/// Large factorizations keep all panels in one allocation with huge pages
/// requested: it is faulted in cheaply even when many fronts start at once
/// (separate fresh panels made concurrent fronts contend in the kernel).
/// Small ones use one heap vector per panel, which reuses freed memory
/// instead of mapping (and faulting in) a fresh arena every time.
enum Panels {
    Arena(Vec<f64>, Vec<usize>),
    Each(Vec<Vec<f64>>),
}

impl Panels {
    #[inline]
    fn get(&self, s: usize) -> &[f64] {
        match self {
            Panels::Arena(v, off) => &v[off[s]..off[s + 1]],
            Panels::Each(p) => &p[s],
        }
    }
}

/// Total panel entries (8 MiB) from which the arena is used.
const ARENA_MIN: usize = 1 << 20;

/// Partial Cholesky of the leading k columns of an n-row matrix with leading dimension `ld` whose
/// trailing updates are restricted to the first `ncols` columns.
pub(crate) unsafe fn potrf_partial_ld(f: *mut f64, n: usize, k: usize, ld: usize, ncols: usize, w: &mut Work, par: bool) -> Result<(), String> {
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
        // the coupling to earlier sub-blocks goes through gemm. Rows are
        // independent, so large panels split them over threads.
        if b1 < n {
            let m = n - b1;
            trsm_rows(f, ld, b0, b1, b1, n, m, w, par);
            // trailing update (lower) of the remaining panel columns:
            // F[b1.., b1..ncols] -= X X[..ncols-b1]^T
            let x = at(b1, b0) as *const f64;
            if ncols > b1 {
                gemm_sub_par(m, ncols - b1, b1 - b0, x, ld, x, ld, 1, at(b1, b1), ld, true, w, par);
            }
        }
        b0 = b1;
    }
    Ok(())
}

/// X[r0..r1, b0..b1] = B * Lbb^-T for the panel rows r0..r1 (m_all: the
/// number of rows of the whole solve, which fixes the gemm path).
unsafe fn trsm_rows_serial(f: *mut f64, ld: usize, b0: usize, b1: usize, r0: usize, r1: usize, m_all: usize, w: &mut Work) {
    const SB: usize = 8;
    let at = |i: usize, j: usize| f.add(i + j * ld);
    let m = r1 - r0;
    let mut j0 = b0;
    while j0 < b1 {
        let j1 = (j0 + SB).min(b1);
        if j0 > b0 {
            // X[:, j0..j1] -= X[:, b0..j0] * L[j0..j1, b0..j0]^T
            let small = super::kernels::is_small(m_all, j1 - j0, j0 - b0);
            gemm_sub_with(m, j1 - j0, j0 - b0, at(r0, b0), ld, at(j0, b0), ld, 1, at(r0, j0), ld, false, small, w);
        }
        for j in j0..j1 {
            let xj = at(r0, j);
            for p in j0..j {
                let l = *at(j, p);
                if l != 0.0 {
                    let xp = at(r0, p);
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
}

/// Rows below a diagonal block are solved in chunks of at least this many
/// rows per thread (a chunk costs ~rows * 48^2 / 2 multiply-adds).
#[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
const TRSM_PAR_ROWS: usize = 512;

#[allow(unused_variables)]
unsafe fn trsm_rows(f: *mut f64, ld: usize, b0: usize, b1: usize, r0: usize, r1: usize, m_all: usize, w: &mut Work, par: bool) {
    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    {
        let nt = rayon::current_num_threads();
        let m = r1 - r0;
        if par && nt > 1 && m >= 2 * TRSM_PAR_ROWS {
            use rayon::prelude::*;
            let rc = ((m + 2 * nt - 1) / (2 * nt)).max(TRSM_PAR_ROWS);
            let nch = (m + rc - 1) / rc;
            #[derive(Clone, Copy)]
            struct P(*mut f64);
            unsafe impl Send for P {}
            unsafe impl Sync for P {}
            impl P {
                fn get(self) -> *mut f64 {
                    self.0
                }
            }
            let fp = P(f);
            (0..nch).into_par_iter().for_each(|c| {
                let f = fp.get();
                let mut wl = Work::take();
                let (a, b) = (r0 + c * rc, (r0 + (c + 1) * rc).min(r1));
                // SAFETY: chunks write disjoint rows; the diagonal block they
                // read (rows b0..b1) is not written here
                trsm_rows_serial(f, ld, b0, b1, a, b, m_all, &mut wl);
                wl.give();
            });
            return;
        }
    }
    trsm_rows_serial(f, ld, b0, b1, r0, r1, m_all, w)
}

/// Partial Cholesky of a front stored as panel P (nf x k) and update matrix
/// C (m x m, m = nf - k): factors the k columns of P and subtracts
/// P[k.., :] P[k.., :]^T from C.
pub(crate) unsafe fn potrf_split(p: *mut f64, nf: usize, k: usize, c: *mut f64, w: &mut Work, par: bool) -> Result<(), String> {
    potrf_partial_ld(p, nf, k, nf, k, w, par)?;
    let m = nf - k;
    if m > 0 && k > 0 {
        let x = p.add(k) as *const f64;
        gemm_sub_par(m, m, k, x, nf, x, nf, 1, c, m, true, w, par);
    }
    Ok(())
}

struct Chol<'a> {
    pool: tree::BufPool,
    sym: &'a Symbolic,
    /// panel arena and offsets, if used
    arena: Option<(tree::Ptrs<*mut f64>, &'a [usize])>,
    colptr: &'a [usize],
    rowidx: &'a [usize],
    vals: &'a [f64],
}

impl Fronts for Chol<'_> {
    /// update matrix (m x m, column-major, lower triangle)
    type Up = (Vec<f64>, usize);
    /// the panel
    type Out = Vec<f64>;  // the panel, when there is no arena

    fn front(&self, s: usize, kids: Vec<Self::Up>, w: &mut Work, par: bool) -> Result<(Vec<f64>, Option<Self::Up>), String> {
        let sym = self.sym;
        let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
        let k = l - f;
        let rows = &sym.sn_rows[s];
        let m = rows.len();
        let nf = k + m;
        // the front is stored as a panel (nf x k) and an update matrix
        // (m x m), both column-major, so neither needs copying afterwards
        let mut panv = vec![];
        let pan: &mut [f64] = match self.arena {
            // SAFETY: panel s is written only by this front; the panels of
            // different supernodes are disjoint ranges of the arena
            Some((p, off)) => unsafe { std::slice::from_raw_parts_mut(p.0.add(off[s]), nf * k) },
            None => {
                panv = vec![0.0; nf * k];
                &mut panv[..]
            }
        };
        let mut cb = self.pool.zeros(m * m);
        // original entries first, then the children in decreasing supernode
        // order (the serial LIFO order); the children's rows are translated
        // to local front rows once
        let cls: Vec<Vec<usize>> = LMAP.with(|lm| {
            let mut lmap = lm.borrow_mut();
            if lmap.len() < sym.n {
                lmap.resize(sym.n, NONE);
            }
            for j in f..l {
                lmap[j] = j - f;
            }
            for (r, &i) in rows.iter().enumerate() {
                lmap[i] = k + r;
            }
            for j in f..l {
                let v = sym.order[j];
                let cj = (j - f) * nf;
                for p in self.colptr[v]..self.colptr[v + 1] {
                    let i = sym.pos[self.rowidx[p]];
                    if i >= j {
                        pan[cj + lmap[i]] += self.vals[p];
                    }
                }
            }
            kids.iter().map(|(_, c)| sym.sn_rows[*c].iter().map(|&r| lmap[r]).collect()).collect()
        });
        let ea: usize = cls.iter().map(|c| c.len() * (c.len() + 1) / 2).sum();
        // SAFETY: extend_add writes only front columns lo..hi; callers give
        // disjoint column ranges to concurrent calls
        let extend_add = |lo: usize, hi: usize, pan: *mut f64, cb: *mut f64| unsafe {
            for ((ccb, _), cl) in kids.iter().zip(&cls) {
                let mc = cl.len();
                for jj in 0..mc {
                    let lj = cl[jj];
                    if lj < lo || lj >= hi {
                        continue;
                    }
                    let src = &ccb[jj * mc..(jj + 1) * mc];
                    if lj < k {
                        let dst = pan.add(lj * nf);
                        for ii in jj..mc {
                            *dst.add(cl[ii]) += src[ii];
                        }
                    } else {
                        let dst = cb.add((lj - k) * m);
                        for ii in jj..mc {
                            *dst.add(cl[ii] - k) += src[ii];
                        }
                    }
                }
            }
        };
        let (pp, cp) = (pan.as_mut_ptr(), cb.as_mut_ptr());
        if !(par && super::tree::par_columns(ea, nf, |lo, hi, p| { let (a, b) = p.0; extend_add(lo, hi, a, b) }, (pp, cp))) {
            extend_add(0, nf, pp, cp);
        }
        for (ccb, _) in kids {
            self.pool.give(ccb);
        }
        unsafe { potrf_split(pan.as_mut_ptr(), nf, k, cb.as_mut_ptr(), w, par)? };
        let up = if m > 0 && sym.sn_parent[s] != NONE {
            Some((cb, s))
        } else {
            self.pool.give(cb);
            None
        };
        Ok((panv, up))
    }
}

impl CholFactor {
    /// Cholesky factorization of the symmetric matrix whose column-compressed
    /// arrays are `colptr`, `rowidx`, `vals` (only the entries on and below the
    /// diagonal are read). `Csr` passes its row arrays, which are the column
    /// arrays of the transpose, i.e. of the same matrix.
    pub fn factor(
        sym: Arc<Symbolic>,
        colptr: &[usize],
        rowidx: &[usize],
        vals: &[f64],
    ) -> Result<CholFactor, String> {
        let par = tree::par_alloc();
        let ns = sym.nsuper();
        let mut off = vec![0usize; ns + 1];
        for s in 0..ns {
            let k = sym.sn_start[s + 1] - sym.sn_start[s];
            off[s + 1] = off[s] + (k + sym.sn_rows[s].len()) * k;
        }
        let panels = if off[ns] >= ARENA_MIN {
            let mut v = vec![0.0; off[ns]];
            tree::advise_huge(&mut v);
            let ptr = tree::Ptrs(v.as_mut_ptr());
            tree::run(&sym, &Chol { pool: tree::BufPool::new(par), sym: &sym, arena: Some((ptr, &off)), colptr, rowidx, vals })?;
            Panels::Arena(v, off)
        } else {
            Panels::Each(tree::run(&sym, &Chol { pool: tree::BufPool::new(par), sym: &sym, arena: None, colptr, rowidx, vals })?)
        };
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
            let pan = self.panels.get(s);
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
            let pan = self.panels.get(s);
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
