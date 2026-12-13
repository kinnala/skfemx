//! Conjugate gradients with an optional diagonal (Jacobi) preconditioner,
//! threaded over CSR row blocks.
//!
//! Every vector operation runs over fixed blocks of `BLOCK` rows. A dot
//! product is the sum of per-block partial sums, each summed sequentially
//! within its block, and the partials are added sequentially in block order
//! after the parallel pass. The blocks do not depend on the thread count, so
//! the iterates, the iteration count and the result are bitwise identical
//! for any number of threads and for the serial build (Pyodide).

use crate::partition::{map_range, SyncPtr};
use crate::sparse::Csr;

/// Rows per block. Fixed: changing it changes the rounding of the dot
/// products, never with the thread count. 4096 rows of a 3D stiffness matrix
/// are a few hundred kB of matrix data per task.
pub const BLOCK: usize = 4096;
/// Below this many rows the same block loop runs serially: a CG iteration
/// on a small matrix is cheaper than starting the tasks.
const PAR_MIN_ROWS: usize = 20_000;

pub struct CgInfo {
    pub x: Vec<f64>,
    pub iterations: usize,
    /// final ||b - A x|| / ||b|| (recursively updated residual)
    pub residual: f64,
    pub converged: bool,
}

const NOT_SPD: &str = "use solver=\"lu\" for matrices that are not symmetric positive definite";

/// Per-block results, in block order.
fn blocks<T: Send>(n: usize, par: bool, f: impl Fn(usize, usize) -> T + Sync + Send) -> Vec<T> {
    map_range(n.div_ceil(BLOCK), par, |b| f(b * BLOCK, ((b + 1) * BLOCK).min(n)))
}

/// Sum of per-block partials in block order.
fn total(parts: &[f64]) -> f64 {
    let mut s = 0.0;
    for &p in parts {
        s += p;
    }
    s
}

/// Solve A x = b for symmetric positive definite A. Stops when
/// ||r|| <= max(rtol ||b||, atol), as scipy's `cg`.
pub fn pcg(a: &Csr, b: &[f64], x0: Option<&[f64]>, rtol: f64, atol: f64, maxiter: usize, jacobi: bool) -> Result<CgInfo, String> {
    let n = a.nrows;
    if a.ncols != n {
        return Err(format!("cg: the matrix must be square, got {} x {}", a.nrows, a.ncols));
    }
    if b.len() != n {
        return Err(format!("cg: right-hand side of length {} for a matrix with {n} rows", b.len()));
    }
    if let Some(x0) = x0 {
        if x0.len() != n {
            return Err(format!("cg: initial guess of length {} for a matrix with {n} rows", x0.len()));
        }
    }
    let par = n >= PAR_MIN_ROWS && crate::parallel_threads() > 1;
    let bnorm = total(&blocks(n, par, |i0, i1| b[i0..i1].iter().map(|v| v * v).sum::<f64>())).sqrt();
    if bnorm == 0.0 {
        return Ok(CgInfo { x: vec![0.0; n], iterations: 0, residual: 0.0, converged: true });
    }
    let tol = (rtol * bnorm).max(atol);

    // inverse diagonal for Jacobi
    let inv_diag: Vec<f64> = if jacobi {
        let mut d = vec![0.0; n];
        for (i, di) in d.iter_mut().enumerate() {
            let row = &a.colidx[a.rowptr[i]..a.rowptr[i + 1]];
            let aii = row.binary_search(&i).map(|p| a.vals[a.rowptr[i] + p]).unwrap_or(0.0);
            if !(aii > 0.0) {
                return Err(format!(
                    "cg: diagonal entry A[{i},{i}] = {aii} is not positive, so the matrix is not symmetric \
                     positive definite (Jacobi needs a positive diagonal); {NOT_SPD}"
                ));
            }
            *di = 1.0 / aii;
        }
        d
    } else {
        vec![]
    };

    // work vectors, allocated once
    let mut x = match x0 {
        Some(x0) => x0.to_vec(),
        None => vec![0.0; n],
    };
    let mut r = vec![0.0; n];
    let mut z = if jacobi { vec![0.0; n] } else { vec![] };
    let mut p = vec![0.0; n];
    let mut q = vec![0.0; n];

    // r = b - A x0, z = M^-1 r, (r.r, r.z)
    if x0.is_some() {
        a.matvec_into(&x, &mut q);
    }
    let start = {
        let (rp, zp) = (SyncPtr(r.as_mut_ptr()), SyncPtr(z.as_mut_ptr()));
        let (q, has_x0) = (&q, x0.is_some());
        let inv = &inv_diag;
        blocks(n, par, move |i0, i1| {
            let (mut rr, mut rz) = (0.0, 0.0);
            for i in i0..i1 {
                let ri = if has_x0 { b[i] - q[i] } else { b[i] };
                // SAFETY: blocks are disjoint
                unsafe { *rp.get().add(i) = ri };
                rr += ri * ri;
                if jacobi {
                    let zi = inv[i] * ri;
                    unsafe { *zp.get().add(i) = zi };
                    rz += ri * zi;
                }
            }
            (rr, rz)
        })
    };
    let mut rr = total(&start.iter().map(|t| t.0).collect::<Vec<_>>());
    let mut rz = if jacobi { total(&start.iter().map(|t| t.1).collect::<Vec<_>>()) } else { rr };
    p.copy_from_slice(if jacobi { &z } else { &r });

    let mut it = 0;
    let mut converged = rr.sqrt() <= tol;
    while !converged && it < maxiter {
        it += 1;
        // q = A p and p.q in one pass
        let pq = {
            let qp = SyncPtr(q.as_mut_ptr());
            let p = &p;
            total(&blocks(n, par, move |i0, i1| {
                let mut s = 0.0;
                for i in i0..i1 {
                    let mut acc = 0.0;
                    for k in a.rowptr[i]..a.rowptr[i + 1] {
                        acc += a.vals[k] * p[a.colidx[k]];
                    }
                    unsafe { *qp.get().add(i) = acc };
                    s += p[i] * acc;
                }
                s
            }))
        };
        if !(pq > 0.0) {
            return Err(format!(
                "cg: breakdown at iteration {it} (p^T A p = {pq:e} <= 0): the matrix is not symmetric \
                 positive definite; {NOT_SPD}"
            ));
        }
        let alpha = rz / pq;
        // x += alpha p, r -= alpha q, z = M^-1 r, (r.r, r.z) in one pass
        let parts = {
            let (xp, rp, zp) = (SyncPtr(x.as_mut_ptr()), SyncPtr(r.as_mut_ptr()), SyncPtr(z.as_mut_ptr()));
            let (p, q, inv) = (&p, &q, &inv_diag);
            blocks(n, par, move |i0, i1| {
                let (mut rr, mut rz) = (0.0, 0.0);
                for i in i0..i1 {
                    unsafe {
                        *xp.get().add(i) += alpha * p[i];
                        let ri = *rp.get().add(i) - alpha * q[i];
                        *rp.get().add(i) = ri;
                        rr += ri * ri;
                        if jacobi {
                            let zi = inv[i] * ri;
                            *zp.get().add(i) = zi;
                            rz += ri * zi;
                        }
                    }
                }
                (rr, rz)
            })
        };
        rr = total(&parts.iter().map(|t| t.0).collect::<Vec<_>>());
        let rz_new = if jacobi { total(&parts.iter().map(|t| t.1).collect::<Vec<_>>()) } else { rr };
        if !rr.is_finite() {
            return Err(format!("cg: the residual is not finite at iteration {it}; {NOT_SPD}"));
        }
        if rr.sqrt() <= tol {
            converged = true;
            break;
        }
        let beta = rz_new / rz;
        rz = rz_new;
        // p = z + beta p
        {
            let pp = SyncPtr(p.as_mut_ptr());
            let zr: &[f64] = if jacobi { &z } else { &r };
            blocks(n, par, move |i0, i1| {
                for i in i0..i1 {
                    unsafe { *pp.get().add(i) = zr[i] + beta * *pp.get().add(i) };
                }
            });
        }
    }
    Ok(CgInfo { x, iterations: it, residual: rr.sqrt() / bnorm, converged })
}
