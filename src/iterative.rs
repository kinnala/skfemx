//! Krylov solvers threaded over CSR row blocks: conjugate gradients, GMRES(m)
//! (restarted, right-preconditioned, modified Gram-Schmidt with Givens
//! rotations) and BiCGStab, with no preconditioner, a diagonal (Jacobi) one
//! or an incomplete LU factorization (`crate::ilu`, applied serially).
//!
//! Every vector operation runs over fixed blocks of `BLOCK` rows. A dot
//! product is the sum of per-block partial sums, each summed sequentially
//! within its block, and the partials are added sequentially in block order
//! after the parallel pass. The blocks do not depend on the thread count, so
//! the iterates, the iteration count and the result are bitwise identical
//! for any number of threads and for the serial build (Pyodide).

use crate::ilu::Ilu;
use crate::partition::{map_range, SyncPtr};
use crate::sparse::Csr;
use std::sync::Arc;

/// Rows per block. Fixed: changing it changes the rounding of the dot
/// products, never with the thread count. 4096 rows of a 3D stiffness matrix
/// are a few hundred kB of matrix data per task.
pub const BLOCK: usize = 4096;
/// Below this many rows the same block loop runs serially: a CG iteration
/// on a small matrix is cheaper than starting the tasks.
const PAR_MIN_ROWS: usize = 20_000;

pub struct KrylovInfo {
    pub x: Vec<f64>,
    /// matrix-vector products (CG, GMRES inner iterations; two per BiCGStab
    /// iteration count as one iteration)
    pub iterations: usize,
    /// final ||b - A x|| / ||b|| (CG: the recursively updated residual)
    pub residual: f64,
    pub converged: bool,
}

/// A preconditioner `z = M^-1 r`.
#[derive(Clone, Debug)]
pub enum Precond {
    None,
    /// the inverse diagonal
    Jacobi(Vec<f64>),
    Ilu(Arc<Ilu>),
}

impl Precond {
    /// The inverse diagonal of `a` (nonzero diagonal entries).
    pub fn jacobi(a: &Csr) -> Result<Precond, String> {
        let mut d = vec![0.0; a.nrows];
        for (i, di) in d.iter_mut().enumerate() {
            let aii = diag(a, i);
            if aii == 0.0 || !aii.is_finite() {
                return Err(format!("diagonal preconditioner: A[{i},{i}] = {aii}"));
            }
            *di = 1.0 / aii;
        }
        Ok(Precond::Jacobi(d))
    }

    /// The inverse diagonal of an SPD matrix for CG (positive diagonal).
    pub fn jacobi_spd(a: &Csr) -> Result<Precond, String> {
        let mut d = vec![0.0; a.nrows];
        for (i, di) in d.iter_mut().enumerate() {
            let aii = diag(a, i);
            if !(aii > 0.0) {
                return Err(format!(
                    "cg: diagonal entry A[{i},{i}] = {aii} is not positive, so the matrix is not symmetric \
                     positive definite (Jacobi needs a positive diagonal); {NOT_SPD}"
                ));
            }
            *di = 1.0 / aii;
        }
        Ok(Precond::Jacobi(d))
    }

    fn size(&self) -> Option<usize> {
        match self {
            Precond::None => None,
            Precond::Jacobi(d) => Some(d.len()),
            Precond::Ilu(f) => Some(f.n),
        }
    }

    /// `z = M^-1 r` (Jacobi threaded over the blocks, ILU serial).
    pub fn apply(&self, r: &[f64], z: &mut [f64], par: bool) {
        match self {
            Precond::None => z.copy_from_slice(r),
            Precond::Jacobi(d) => {
                let zp = SyncPtr(z.as_mut_ptr());
                blocks(r.len(), par, move |i0, i1| {
                    for i in i0..i1 {
                        // SAFETY: blocks are disjoint
                        unsafe { *zp.get().add(i) = d[i] * r[i] };
                    }
                });
            }
            Precond::Ilu(f) => f.apply(r, z),
        }
    }
}

fn diag(a: &Csr, i: usize) -> f64 {
    let row = &a.colidx[a.rowptr[i]..a.rowptr[i + 1]];
    row.binary_search(&i).map(|p| a.vals[a.rowptr[i] + p]).unwrap_or(0.0)
}

/// Deterministic dot product (block partial sums in block order).
fn dot(x: &[f64], y: &[f64], par: bool) -> f64 {
    total(&blocks(x.len(), par, |i0, i1| {
        let mut s = 0.0;
        for i in i0..i1 {
            s += x[i] * y[i];
        }
        s
    }))
}

/// `y = A x`, threaded over the blocks.
fn matvec(a: &Csr, x: &[f64], y: &mut [f64], par: bool) {
    let yp = SyncPtr(y.as_mut_ptr());
    blocks(a.nrows, par, move |i0, i1| {
        for i in i0..i1 {
            let mut acc = 0.0;
            for k in a.rowptr[i]..a.rowptr[i + 1] {
                acc += a.vals[k] * x[a.colidx[k]];
            }
            // SAFETY: blocks are disjoint
            unsafe { *yp.get().add(i) = acc };
        }
    });
}

/// Common checks; returns (n, par, ||b||).
fn setup(name: &str, a: &Csr, b: &[f64], x0: Option<&[f64]>, pc: &Precond) -> Result<(usize, bool, f64), String> {
    let n = a.nrows;
    if a.ncols != n {
        return Err(format!("{name}: the matrix must be square, got {} x {}", a.nrows, a.ncols));
    }
    if b.len() != n {
        return Err(format!("{name}: right-hand side of length {} for a matrix with {n} rows", b.len()));
    }
    if let Some(x0) = x0 {
        if x0.len() != n {
            return Err(format!("{name}: initial guess of length {} for a matrix with {n} rows", x0.len()));
        }
    }
    if pc.size().is_some_and(|m| m != n) {
        return Err(format!("{name}: the preconditioner is for {} unknowns, the matrix has {n}", pc.size().unwrap()));
    }
    let par = n >= PAR_MIN_ROWS && crate::parallel_threads() > 1;
    Ok((n, par, dot(b, b, par).sqrt()))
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

/// Solve A x = b for symmetric positive definite A (preconditioned by a
/// symmetric positive definite M for the theory; ILU is accepted, as with
/// scikit-fem). Stops when ||r|| <= max(rtol ||b||, atol), as scipy's `cg`.
pub fn pcg(a: &Csr, b: &[f64], x0: Option<&[f64]>, rtol: f64, atol: f64, maxiter: usize, pc: &Precond) -> Result<KrylovInfo, String> {
    let (n, par, bnorm) = setup("cg", a, b, x0, pc)?;
    if bnorm == 0.0 {
        return Ok(KrylovInfo { x: vec![0.0; n], iterations: 0, residual: 0.0, converged: true });
    }
    let tol = (rtol * bnorm).max(atol);
    // Jacobi is applied inside the fused loops; other preconditioners after them
    let empty = vec![];
    let (jacobi, inv_diag, general) = match pc {
        Precond::None => (false, &empty, false),
        Precond::Jacobi(d) => (true, d, false),
        Precond::Ilu(_) => (false, &empty, true),
    };

    // work vectors, allocated once
    let mut x = match x0 {
        Some(x0) => x0.to_vec(),
        None => vec![0.0; n],
    };
    let mut r = vec![0.0; n];
    let mut z = if jacobi || general { vec![0.0; n] } else { vec![] };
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
    if general {
        pc.apply(&r, &mut z, par);
        rz = dot(&r, &z, par);
    }
    p.copy_from_slice(if jacobi || general { &z } else { &r });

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
        let mut rz_new = if jacobi { total(&parts.iter().map(|t| t.1).collect::<Vec<_>>()) } else { rr };
        if !rr.is_finite() {
            return Err(format!("cg: the residual is not finite at iteration {it}; {NOT_SPD}"));
        }
        if rr.sqrt() <= tol {
            converged = true;
            break;
        }
        if general {
            pc.apply(&r, &mut z, par);
            rz_new = dot(&r, &z, par);
        }
        let beta = rz_new / rz;
        rz = rz_new;
        // p = z + beta p
        {
            let pp = SyncPtr(p.as_mut_ptr());
            let zr: &[f64] = if jacobi || general { &z } else { &r };
            blocks(n, par, move |i0, i1| {
                for i in i0..i1 {
                    unsafe { *pp.get().add(i) = zr[i] + beta * *pp.get().add(i) };
                }
            });
        }
    }
    Ok(KrylovInfo { x, iterations: it, residual: rr.sqrt() / bnorm, converged })
}

/// `r = b - A x`, returning ||r||.
fn residual(a: &Csr, b: &[f64], x: &[f64], r: &mut [f64], par: bool) -> f64 {
    matvec(a, x, r, par);
    for (ri, bi) in r.iter_mut().zip(b) {
        *ri = bi - *ri;
    }
    dot(r, r, par).sqrt()
}

/// Restarted GMRES(`restart`), right-preconditioned: the residual it
/// monitors is the true one. `maxiter` counts restart cycles, as scipy's
/// `gmres`. Stops when ||b - A x|| <= max(rtol ||b||, atol).
pub fn gmres(
    a: &Csr,
    b: &[f64],
    x0: Option<&[f64]>,
    rtol: f64,
    atol: f64,
    maxiter: usize,
    restart: usize,
    pc: &Precond,
) -> Result<KrylovInfo, String> {
    let (n, par, bnorm) = setup("gmres", a, b, x0, pc)?;
    if bnorm == 0.0 {
        return Ok(KrylovInfo { x: vec![0.0; n], iterations: 0, residual: 0.0, converged: true });
    }
    let tol = (rtol * bnorm).max(atol);
    let m = restart.clamp(1, n.max(1));
    let mut x = x0.map_or_else(|| vec![0.0; n], |v| v.to_vec());
    let mut r = vec![0.0; n];
    let mut beta = residual(a, b, &x, &mut r, par);
    let mut v: Vec<Vec<f64>> = vec![vec![0.0; n]; m + 1];
    let (mut z, mut w) = (vec![0.0; n], vec![0.0; n]);
    let mut h = vec![vec![0.0; m]; m + 1];
    let (mut cs, mut sn, mut g) = (vec![0.0; m], vec![0.0; m], vec![0.0; m + 1]);
    let mut its = 0;
    let mut cycles = 0;
    while beta > tol && cycles < maxiter {
        cycles += 1;
        for (vi, ri) in v[0].iter_mut().zip(&r) {
            *vi = ri / beta;
        }
        g.iter_mut().for_each(|x| *x = 0.0);
        g[0] = beta;
        let mut k = 0;
        while k < m {
            pc.apply(&v[k], &mut z, par);
            matvec(a, &z, &mut w, par);
            its += 1;
            // modified Gram-Schmidt
            for i in 0..=k {
                let hik = dot(&w, &v[i], par);
                h[i][k] = hik;
                for (wj, vj) in w.iter_mut().zip(&v[i]) {
                    *wj -= hik * vj;
                }
            }
            let hn = dot(&w, &w, par).sqrt();
            h[k + 1][k] = hn;
            if hn != 0.0 {
                for (vj, wj) in v[k + 1].iter_mut().zip(&w) {
                    *vj = wj / hn;
                }
            }
            // previous rotations, then a new one zeroing h[k + 1][k]
            for i in 0..k {
                let t = cs[i] * h[i][k] + sn[i] * h[i + 1][k];
                h[i + 1][k] = -sn[i] * h[i][k] + cs[i] * h[i + 1][k];
                h[i][k] = t;
            }
            let d = h[k][k].hypot(h[k + 1][k]);
            let (c, s) = if d == 0.0 { (1.0, 0.0) } else { (h[k][k] / d, h[k + 1][k] / d) };
            cs[k] = c;
            sn[k] = s;
            h[k][k] = d;
            h[k + 1][k] = 0.0;
            g[k + 1] = -s * g[k];
            g[k] *= c;
            k += 1;
            if g[k].abs() <= tol || hn == 0.0 {
                break;
            }
        }
        // y = H^-1 g, x += M^-1 (V y)
        let mut y = vec![0.0; k];
        for i in (0..k).rev() {
            let mut s = g[i];
            for j in i + 1..k {
                s -= h[i][j] * y[j];
            }
            y[i] = if h[i][i] != 0.0 { s / h[i][i] } else { 0.0 };
        }
        w.iter_mut().for_each(|x| *x = 0.0);
        for (i, yi) in y.iter().enumerate() {
            for (wj, vj) in w.iter_mut().zip(&v[i]) {
                *wj += yi * vj;
            }
        }
        pc.apply(&w, &mut z, par);
        for (xi, zi) in x.iter_mut().zip(&z) {
            *xi += zi;
        }
        beta = residual(a, b, &x, &mut r, par);
        if !beta.is_finite() {
            return Err(format!("gmres: the residual is not finite after {its} iterations"));
        }
    }
    Ok(KrylovInfo { x, iterations: its, residual: beta / bnorm, converged: beta <= tol })
}

/// BiCGStab, right-preconditioned. Stops when ||b - A x|| <= max(rtol
/// ||b||, atol); `maxiter` counts iterations (two products with A each). A
/// breakdown ends the iteration with the last iterate, not converged.
pub fn bicgstab(a: &Csr, b: &[f64], x0: Option<&[f64]>, rtol: f64, atol: f64, maxiter: usize, pc: &Precond) -> Result<KrylovInfo, String> {
    let (n, par, bnorm) = setup("bicgstab", a, b, x0, pc)?;
    if bnorm == 0.0 {
        return Ok(KrylovInfo { x: vec![0.0; n], iterations: 0, residual: 0.0, converged: true });
    }
    let tol = (rtol * bnorm).max(atol);
    let mut x = x0.map_or_else(|| vec![0.0; n], |v| v.to_vec());
    let mut r = vec![0.0; n];
    let mut rn = residual(a, b, &x, &mut r, par);
    let rhat = r.clone();
    let (mut p, mut v) = (vec![0.0; n], vec![0.0; n]);
    let (mut phat, mut shat, mut s, mut t) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let (mut rho_prev, mut alpha, mut omega) = (1.0, 1.0, 1.0);
    let mut it = 0;
    while rn > tol && it < maxiter {
        it += 1;
        let rho = dot(&rhat, &r, par);
        if rho == 0.0 || !rho.is_finite() {
            // breakdown: stop with the last iterate, not converged (as SciPy)
            break;
        }
        if it == 1 {
            p.copy_from_slice(&r);
        } else {
            let beta = (rho / rho_prev) * (alpha / omega);
            for i in 0..n {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
        }
        pc.apply(&p, &mut phat, par);
        matvec(a, &phat, &mut v, par);
        alpha = rho / dot(&rhat, &v, par);
        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }
        let sn = dot(&s, &s, par).sqrt();
        if sn <= tol {
            for i in 0..n {
                x[i] += alpha * phat[i];
            }
            r.copy_from_slice(&s);
            break;
        }
        pc.apply(&s, &mut shat, par);
        matvec(a, &shat, &mut t, par);
        let tt = dot(&t, &t, par);
        omega = if tt == 0.0 { 0.0 } else { dot(&t, &s, par) / tt };
        for i in 0..n {
            x[i] += alpha * phat[i] + omega * shat[i];
            r[i] = s[i] - omega * t[i];
        }
        rn = dot(&r, &r, par).sqrt();
        if !rn.is_finite() {
            return Err(format!("bicgstab: the residual is not finite at iteration {it}"));
        }
        if omega == 0.0 {
            break;
        }
        rho_prev = rho;
    }
    // the true residual
    let rn = residual(a, b, &x, &mut r, par);
    Ok(KrylovInfo { x, iterations: it, residual: rn / bnorm, converged: rn <= tol })
}
