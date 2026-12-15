//! Symmetric generalized eigenproblems `A x = lambda M x` (A symmetric, M
//! symmetric positive definite): Lanczos in the M-inner product with full
//! reorthogonalization and thick restart (the symmetric Krylov-Schur
//! method), on
//!
//! * shift-invert, `OP = (A - sigma M)^-1 M`, with `A - sigma M` factored once
//!   (Cholesky, or LU: see [`Factor`]): the eigenvalues nearest `sigma`,
//!   `lambda = sigma + 1 / theta`;
//! * the regular mode, `OP = M^-1 A` (Cholesky of M): the eigenvalues of
//!   largest magnitude or largest value.
//!
//! The Ritz vectors are M-orthonormal; the eigenvalues are returned in
//! increasing order. Every reduction is a sum over fixed
//! blocks (see `iterative`), so the results do not depend on the thread
//! count.

use crate::partition::map_range;
use crate::sparse::Csr;

const BLOCK: usize = crate::iterative::BLOCK;

fn dot(x: &[f64], y: &[f64], par: bool) -> f64 {
    let parts = map_range(x.len().div_ceil(BLOCK), par, |b| {
        let (i0, i1) = (b * BLOCK, ((b + 1) * BLOCK).min(x.len()));
        let mut s = 0.0;
        for i in i0..i1 {
            s += x[i] * y[i];
        }
        s
    });
    let mut s = 0.0;
    for p in parts {
        s += p;
    }
    s
}

/// Which eigenvalues.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Which {
    /// largest magnitude (nearest `sigma` with a shift)
    LargestMagnitude,
    /// largest algebraic (regular mode)
    LargestAlgebraic,
}

/// The factorization of `A - sigma M` (shift-invert).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Factor {
    Lu,
    /// Cholesky; `A - sigma M` is positive definite only for `sigma` below
    /// the smallest eigenvalue, otherwise LU is used
    Cholesky,
}

pub struct Eigen {
    /// the factorization used: "cholesky" or "lu" (shift-invert), "cholesky
    /// of M" (regular mode)
    pub factorization: &'static str,
    pub values: Vec<f64>,
    /// `vectors[i]`: the eigenvector of `values[i]`, M-normalized
    pub vectors: Vec<Vec<f64>>,
    pub restarts: usize,
    pub converged: bool,
}

/// Eigenvalues and eigenvectors of a small symmetric matrix (cyclic Jacobi):
/// `(theta, S)` with `S[j][i]` component `j` of vector `i`.
fn small_eigh(t: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let m = t.len();
    let mut a: Vec<Vec<f64>> = t.to_vec();
    let mut s: Vec<Vec<f64>> = (0..m).map(|i| (0..m).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    for _ in 0..100 {
        let off: f64 = (0..m).flat_map(|i| (0..m).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| a[i][j] * a[i][j]).sum();
        let diag: f64 = (0..m).map(|i| a[i][i] * a[i][i]).sum();
        if off <= 1e-30 * diag.max(f64::MIN_POSITIVE) {
            break;
        }
        for p in 0..m {
            for q in p + 1..m {
                if a[p][q] == 0.0 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let tt = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let tt = if theta == 0.0 { 1.0 } else { tt };
                let c = 1.0 / (tt * tt + 1.0).sqrt();
                let sn = tt * c;
                // columns p, q of a and s, then rows p, q of a
                for row in a.iter_mut().chain(s.iter_mut()) {
                    let (xp, xq) = (row[p], row[q]);
                    row[p] = c * xp - sn * xq;
                    row[q] = sn * xp + c * xq;
                }
                let (rp, rq) = (a[p].clone(), a[q].clone());
                for (k, (xp, xq)) in rp.iter().zip(&rq).enumerate() {
                    a[p][k] = c * xp - sn * xq;
                    a[q][k] = sn * xp + c * xq;
                }
            }
        }
    }
    ((0..m).map(|i| a[i][i]).collect(), s)
}

/// `k` eigenpairs of `A x = lambda M x`. With `sigma`, those nearest
/// `sigma` (shift-invert); otherwise those of largest magnitude or value.
/// `ncv`: the size of the Lanczos basis (default `max(2 k + 1, 20)`), `tol`:
/// the relative residual of the Ritz values (default 1e-13), `maxiter`:
/// restarts.
#[allow(clippy::too_many_arguments)]
pub fn eigsh(
    a: &Csr,
    m: &Csr,
    k: usize,
    sigma: Option<f64>,
    which: Which,
    ncv: Option<usize>,
    tol: Option<f64>,
    maxiter: Option<usize>,
    factor: Factor,
) -> Result<Eigen, String> {
    let n = a.nrows;
    if a.ncols != n || m.nrows != n || m.ncols != n {
        return Err("eigsh: A and M must be square matrices of the same size".into());
    }
    if k == 0 || k >= n {
        return Err(format!("eigsh: k = {k} must be between 1 and n - 1 = {}", n.saturating_sub(1)));
    }
    if !a.is_symmetric() || !m.is_symmetric() {
        return Err("eigsh: A and M must be symmetric (unsymmetric eigenproblems are not supported)".into());
    }
    let par = n >= 20_000 && crate::parallel_threads() > 1;
    // the operator
    enum Op {
        Lu(crate::direct::LuFactor),
        Chol(crate::direct::CholFactor),
        Regular(crate::direct::CholFactor),
    }
    let lu = |k: &Csr| -> Result<Op, String> {
        Ok(Op::Lu(k.lu().map_err(|e| format!("eigsh: A - sigma M could not be factored ({e}); is sigma an eigenvalue?"))?))
    };
    let op = match sigma {
        Some(s) => {
            let k = a.add(m, 1.0, -s)?;
            match factor {
                Factor::Lu => lu(&k)?,
                Factor::Cholesky => match k.cholesky() {
                    Ok(f) => Op::Chol(f),
                    // indefinite: sigma above the smallest eigenvalue
                    Err(e) if e.contains("positive definite") => lu(&k)?,
                    Err(e) => return Err(format!("eigsh: A - sigma M could not be factored ({e})")),
                },
            }
        }
        None => Op::Regular(m.cholesky().map_err(|e| format!("eigsh: M must be symmetric positive definite ({e})"))?),
    };
    let factorization = match op {
        Op::Lu(_) => "lu",
        Op::Chol(_) => "cholesky",
        Op::Regular(_) => "cholesky of M",
    };
    let apply = |v: &[f64], mv: &[f64]| -> Vec<f64> {
        match &op {
            Op::Lu(f) => f.solve(mv),
            Op::Chol(f) => f.solve(mv),
            Op::Regular(f) => f.solve(&a.matvec(v).unwrap()),
        }
    };
    let ncv = ncv.unwrap_or((2 * k + 1).max(20)).clamp(k + 2, n);
    let tol = tol.filter(|&t| t > 0.0).unwrap_or(1e-13);
    let maxiter = maxiter.unwrap_or(10 * n.max(100));
    // M-orthonormal basis and M times it
    let mut v: Vec<Vec<f64>> = Vec::with_capacity(ncv + 1);
    let mut mv: Vec<Vec<f64>> = Vec::with_capacity(ncv + 1);
    let mnorm = |x: &[f64]| -> Result<(f64, Vec<f64>), String> {
        let mx = m.matvec(x).unwrap();
        let s = dot(x, &mx, par);
        if s.is_nan() || s <= 0.0 {
            return Err("eigsh: M is not positive definite".into());
        }
        Ok((s.sqrt(), mx))
    };
    // a fixed start vector, so that the results are reproducible
    let start: Vec<f64> = (0..n).map(|i| 1.0 + 0.5 * ((i as f64) * 0.618_033_988_7).sin()).collect();
    let (s0, ms0) = mnorm(&start)?;
    v.push(start.iter().map(|x| x / s0).collect());
    mv.push(ms0.iter().map(|x| x / s0).collect());
    let mut t = vec![vec![0.0; ncv]; ncv];
    let mut j0 = 0;
    let mut restarts = 0;
    let wanted = |th: f64| match which {
        Which::LargestMagnitude => th.abs(),
        Which::LargestAlgebraic => th,
    };
    loop {
        // expand the basis to ncv vectors; OP V = V T + beta v_ncv e_last^T
        let mut beta = 0.0;
        for j in j0..ncv {
            let mut w = apply(&v[j], &mv[j]);
            // full reorthogonalization, twice (classical Gram-Schmidt)
            let mut h = vec![0.0; j + 1];
            for _ in 0..2 {
                for i in 0..=j {
                    let c = dot(&w, &mv[i], par);
                    h[i] += c;
                    for (wk, vk) in w.iter_mut().zip(&v[i]) {
                        *wk -= c * vk;
                    }
                }
            }
            for i in 0..=j {
                t[i][j] = h[i];
                t[j][i] = h[i];
            }
            let (b, mw) = mnorm(&w)?;
            beta = b;
            let hmax = h.iter().fold(0.0f64, |a, x| a.max(x.abs())).max(f64::MIN_POSITIVE);
            let (vn, mvn) = if b > 1e-14 * hmax {
                (w.iter().map(|x| x / b).collect::<Vec<_>>(), mw.iter().map(|x| x / b).collect::<Vec<_>>())
            } else {
                // an invariant subspace: continue with another direction
                beta = 0.0;
                let mut r: Vec<f64> = (0..n).map(|i| ((i * 7919 + j * 104_729) % 1000) as f64 / 1000.0 - 0.5).collect();
                for _ in 0..2 {
                    for i in 0..=j {
                        let c = dot(&r, &mv[i], par);
                        for (rk, vk) in r.iter_mut().zip(&v[i]) {
                            *rk -= c * vk;
                        }
                    }
                }
                let (b2, mr) = mnorm(&r)?;
                (r.iter().map(|x| x / b2).collect(), mr.iter().map(|x| x / b2).collect())
            };
            v.push(vn);
            mv.push(mvn);
        }
        let (theta, s) = small_eigh(&t);
        let mut order: Vec<usize> = (0..ncv).collect();
        order.sort_by(|&p, &q| wanted(theta[q]).total_cmp(&wanted(theta[p])).then(p.cmp(&q)));
        let last = ncv - 1;
        let conv = |i: usize| (beta * s[last][i]).abs() <= tol * theta[i].abs().max(1e-300);
        let nconv = order[..k].iter().filter(|&&i| conv(i)).count();
        restarts += 1;
        if nconv == k || restarts >= maxiter {
            let mut pairs: Vec<(f64, Vec<f64>)> = order[..k]
                .iter()
                .map(|&i| {
                    let mut x = vec![0.0; n];
                    for (j, vj) in v.iter().enumerate().take(ncv) {
                        let c = s[j][i];
                        for (xk, vk) in x.iter_mut().zip(vj) {
                            *xk += c * vk;
                        }
                    }
                    // the sign: the largest component positive
                    let big = x.iter().copied().fold(0.0f64, |a, b| if b.abs() > a.abs() { b } else { a });
                    if big < 0.0 {
                        x.iter_mut().for_each(|c| *c = -*c);
                    }
                    let lambda = match sigma {
                        Some(sg) => sg + 1.0 / theta[i],
                        None => theta[i],
                    };
                    (lambda, x)
                })
                .collect();
            pairs.sort_by(|p, q| p.0.total_cmp(&q.0));
            let converged = nconv == k;
            let (values, vectors) = pairs.into_iter().unzip();
            return Ok(Eigen { factorization, values, vectors, restarts, converged });
        }
        // thick restart: keep the l most wanted Ritz vectors, then the residual
        let l = (k + (ncv - k) / 2).min(ncv - 1);
        let keep = &order[..l];
        let newv: Vec<Vec<f64>> = keep
            .iter()
            .map(|&i| {
                let mut x = vec![0.0; n];
                for (j, vj) in v.iter().enumerate().take(ncv) {
                    let c = s[j][i];
                    for (xk, vk) in x.iter_mut().zip(vj) {
                        *xk += c * vk;
                    }
                }
                x
            })
            .collect();
        let newmv: Vec<Vec<f64>> = keep
            .iter()
            .map(|&i| {
                let mut x = vec![0.0; n];
                for (j, mj) in mv.iter().enumerate().take(ncv) {
                    let c = s[j][i];
                    for (xk, mk) in x.iter_mut().zip(mj) {
                        *xk += c * mk;
                    }
                }
                x
            })
            .collect();
        let (res, mres) = (v.swap_remove(ncv), mv.swap_remove(ncv));
        v = newv;
        mv = newmv;
        v.push(res);
        mv.push(mres);
        t = vec![vec![0.0; ncv]; ncv];
        for (r, &i) in keep.iter().enumerate() {
            t[r][r] = theta[i];
        }
        j0 = l;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 1D Laplacian with the lumped mass: lambda_j = 2 - 2 cos(j pi / (n + 1)).
    #[test]
    fn laplace_1d() {
        let n = 200;
        let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
        for i in 0..n {
            r.push(i);
            c.push(i);
            v.push(2.0);
            if i > 0 {
                r.push(i);
                c.push(i - 1);
                v.push(-1.0);
                r.push(i - 1);
                c.push(i);
                v.push(-1.0);
            }
        }
        let a = Csr::from_triplets(n, n, &r, &c, &v);
        let m = Csr::from_triplets(n, n, &(0..n).collect::<Vec<_>>(), &(0..n).collect::<Vec<_>>(), &vec![1.0; n]);
        let exact = |j: usize| 2.0 - 2.0 * (j as f64 * std::f64::consts::PI / (n + 1) as f64).cos();
        for f in [Factor::Lu, Factor::Cholesky] {
            let e = eigsh(&a, &m, 5, Some(0.0), Which::LargestMagnitude, None, None, None, f).unwrap();
            assert_eq!(e.factorization, if f == Factor::Lu { "lu" } else { "cholesky" });
            for (i, lam) in e.values.iter().enumerate() {
                assert!((lam - exact(i + 1)).abs() < 1e-10 * exact(i + 1), "{lam} {}", exact(i + 1));
            }
        }
        // a shift inside the spectrum: A - sigma M is indefinite, LU is used
        let e = eigsh(&a, &m, 3, Some(1.01), Which::LargestMagnitude, None, None, None, Factor::Cholesky).unwrap();
        assert_eq!(e.factorization, "lu");
        assert!(e.values.iter().all(|l| (l - 1.01).abs() < 0.1));
        let e = eigsh(&a, &m, 5, Some(0.0), Which::LargestMagnitude, None, None, None, Factor::Cholesky).unwrap();
        assert!(e.converged);
        for (i, lam) in e.values.iter().enumerate() {
            assert!((lam - exact(i + 1)).abs() < 1e-10 * exact(i + 1), "{lam} {}", exact(i + 1));
        }
        let e = eigsh(&a, &m, 3, None, Which::LargestAlgebraic, None, None, None, Factor::Lu).unwrap();
        for (i, lam) in e.values.iter().enumerate() {
            assert!((lam - exact(n - 2 + i)).abs() < 1e-10, "{lam}");
        }
    }
}
