//! Incomplete LU factorizations of CSR matrices, as preconditioners:
//!
//! * ILU(0): no fill outside the pattern of the matrix (its diagonal added);
//! * ILUT(drop_tol, fill_factor) (Saad's ILUT): in each row the entries
//!   smaller than `drop_tol` times the norm of the row of A are dropped, and
//!   at most `ceil(fill_factor * nnz(row of A))` entries are kept in each of
//!   L and U, the largest ones (in practice the drop tolerance limits the
//!   fill well below these bounds). scikit-fem's `build_pc_ilu(A,
//!   drop_tol=1e-4, fill_factor=20)` calls SciPy's `spilu` (SuperLU's ILUTP,
//!   with a column ordering and row pivoting), which drops and fills
//!   differently: the factors are comparable, not equal.
//!
//! Saddle points: the rows whose diagonal entry is zero or below
//! `WEAK_DIAG` times the largest entry of the row (the zero block of a
//! saddle-point matrix, e.g. the pressure of Taylor-Hood Stokes) are moved
//! after all the others, by a symmetric permutation in their order, before
//! the factorization: their pivots then come from the elimination of all
//! the rows they couple to (an approximate Schur complement). Without it
//! (in the interleaved DOF order of a composite basis) most of those pivots
//! vanish. SuperLU's ILUTP handles them by pivoting instead.
//!
//! Pivots: a diagonal entry of U smaller than `PIVOT_REL` times the largest
//! entry of its row of A (or than `PIVOT_ABS` times the largest entry of A
//! for empty rows) is replaced by that bound, with its sign (positive for
//! zeros), and the replacements are counted in `Ilu::shifted`.
//!
//! The factorization and the triangular solves are serial, so the result is
//! the same for any thread count.

use crate::sparse::Csr;
use std::collections::BTreeSet;

pub const PIVOT_REL: f64 = 1e-8;
pub const PIVOT_ABS: f64 = 1e-8;
pub const WEAK_DIAG: f64 = 1e-12;

#[derive(Debug)]
pub struct Ilu {
    pub n: usize,
    /// strictly lower part of L (unit diagonal), CSR, columns increasing
    lp: Vec<usize>,
    li: Vec<usize>,
    lv: Vec<f64>,
    /// U without its diagonal, CSR, columns increasing
    up: Vec<usize>,
    ui: Vec<usize>,
    uv: Vec<f64>,
    /// inverse diagonal of U
    dinv: Vec<f64>,
    /// number of pivots replaced
    pub shifted: usize,
    /// the symmetric permutation, new index -> original (rows with a weak
    /// diagonal last), if any row has a weak diagonal
    perm: Option<Vec<usize>>,
    moved: usize,
}

impl Ilu {
    pub fn nnz(&self) -> usize {
        self.li.len() + self.ui.len() + self.n
    }

    /// Solve L U z = r (with the permutation, if any).
    pub fn apply(&self, r: &[f64], z: &mut [f64]) {
        match &self.perm {
            None => self.apply_lu(r, z),
            Some(p) => {
                let rp: Vec<f64> = p.iter().map(|&o| r[o]).collect();
                let mut zp = vec![0.0; self.n];
                self.apply_lu(&rp, &mut zp);
                for (new, &old) in p.iter().enumerate() {
                    z[old] = zp[new];
                }
            }
        }
    }

    /// Rows with a weak diagonal, moved after the others.
    pub fn moved(&self) -> usize {
        self.moved
    }

    /// The permutation putting the rows with a weak diagonal last, if any,
    /// and the permuted matrix.
    fn reorder(a: &Csr) -> Option<(Vec<usize>, usize, Csr)> {
        let n = a.nrows;
        let weak: Vec<bool> = (0..n)
            .map(|i| {
                let row = &a.vals[a.rowptr[i]..a.rowptr[i + 1]];
                let rmax = row.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let d = a.colidx[a.rowptr[i]..a.rowptr[i + 1]].binary_search(&i).map_or(0.0, |p| row[p]);
                rmax > 0.0 && d.abs() <= WEAK_DIAG * rmax
            })
            .collect();
        if !weak.iter().any(|&w| w) {
            return None;
        }
        let perm: Vec<usize> = (0..n).filter(|&i| !weak[i]).chain((0..n).filter(|&i| weak[i])).collect();
        let mut inv = vec![0; n];
        for (new, &old) in perm.iter().enumerate() {
            inv[old] = new;
        }
        let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
        for i in 0..n {
            for k in a.rowptr[i]..a.rowptr[i + 1] {
                r.push(inv[i]);
                c.push(inv[a.colidx[k]]);
                v.push(a.vals[k]);
            }
        }
        let moved = weak.iter().filter(|&&w| w).count();
        Some((perm, moved, Csr::from_triplets(n, n, &r, &c, &v)))
    }

    /// ILU(0), the rows with a weak diagonal moved last.
    pub fn ilu0(a: &Csr) -> Result<Ilu, String> {
        Ilu::check(a)?;
        match Ilu::reorder(a) {
            None => Ilu::ilu0_raw(a),
            Some((p, moved, b)) => Ilu::ilu0_raw(&b).map(|f| Ilu { perm: Some(p), moved, ..f }),
        }
    }

    /// ILUT, the rows with a weak diagonal moved last.
    pub fn ilut(a: &Csr, drop_tol: f64, fill_factor: f64) -> Result<Ilu, String> {
        Ilu::check(a)?;
        match Ilu::reorder(a) {
            None => Ilu::ilut_raw(a, drop_tol, fill_factor),
            Some((p, moved, b)) => Ilu::ilut_raw(&b, drop_tol, fill_factor).map(|f| Ilu { perm: Some(p), moved, ..f }),
        }
    }

    fn apply_lu(&self, r: &[f64], z: &mut [f64]) {
        let n = self.n;
        // forward: L y = r (in z)
        for i in 0..n {
            let mut s = r[i];
            for k in self.lp[i]..self.lp[i + 1] {
                s -= self.lv[k] * z[self.li[k]];
            }
            z[i] = s;
        }
        // backward: U z = y
        for i in (0..n).rev() {
            let mut s = z[i];
            for k in self.up[i]..self.up[i + 1] {
                s -= self.uv[k] * z[self.ui[k]];
            }
            z[i] = s * self.dinv[i];
        }
    }

    fn check(a: &Csr) -> Result<(), String> {
        if a.nrows != a.ncols {
            return Err(format!("ilu: the matrix must be square, got {} x {}", a.nrows, a.ncols));
        }
        Ok(())
    }

    /// The pivot bound of row `i` (see the module documentation).
    fn bound(a: &Csr, i: usize, amax: f64) -> f64 {
        let rmax = a.vals[a.rowptr[i]..a.rowptr[i + 1]].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if rmax > 0.0 {
            PIVOT_REL * rmax
        } else {
            (PIVOT_ABS * amax).max(f64::MIN_POSITIVE)
        }
    }

    fn pivot(d: f64, bound: f64, shifted: &mut usize) -> f64 {
        if d.abs() >= bound && d.is_finite() {
            return d;
        }
        *shifted += 1;
        if d < 0.0 {
            -bound
        } else {
            bound
        }
    }

    /// ILU(0) on the pattern of `a` plus its diagonal.
    fn ilu0_raw(a: &Csr) -> Result<Ilu, String> {
        let n = a.nrows;
        let amax = a.vals.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let (mut lp, mut li, mut lv): (Vec<usize>, Vec<usize>, Vec<f64>) = (vec![0], vec![], vec![]);
        let (mut up, mut ui, mut uv): (Vec<usize>, Vec<usize>, Vec<f64>) = (vec![0], vec![], vec![]);
        let mut dinv = vec![0.0; n];
        let mut shifted = 0;
        // dense work row and the position of each column in it (pattern only)
        let mut w = vec![0.0; n];
        let mut inpat = vec![false; n];
        // start of U's row in (ui, uv) for every row done
        for i in 0..n {
            let row = &a.colidx[a.rowptr[i]..a.rowptr[i + 1]];
            let mut cols: Vec<usize> = row.to_vec();
            if row.binary_search(&i).is_err() {
                cols.push(i);
                cols.sort_unstable();
            }
            for &j in &cols {
                inpat[j] = true;
                w[j] = 0.0;
            }
            for k in a.rowptr[i]..a.rowptr[i + 1] {
                w[a.colidx[k]] = a.vals[k];
            }
            for &k in cols.iter().filter(|&&k| k < i) {
                let f = w[k] * dinv[k];
                w[k] = f;
                if f == 0.0 {
                    continue;
                }
                for q in up[k]..up[k + 1] {
                    let j = ui[q];
                    if inpat[j] {
                        w[j] -= f * uv[q];
                    }
                }
            }
            let d = Ilu::pivot(w[i], Ilu::bound(a, i, amax), &mut shifted);
            dinv[i] = 1.0 / d;
            for &j in &cols {
                if j < i {
                    li.push(j);
                    lv.push(w[j]);
                } else if j > i {
                    ui.push(j);
                    uv.push(w[j]);
                }
                inpat[j] = false;
            }
            lp.push(li.len());
            up.push(ui.len());
        }
        Ok(Ilu { n, lp, li, lv, up, ui, uv, dinv, shifted, perm: None, moved: 0 })
    }

    /// ILUT with the given drop tolerance and fill factor.
    fn ilut_raw(a: &Csr, drop_tol: f64, fill_factor: f64) -> Result<Ilu, String> {
        if drop_tol.is_nan() || drop_tol < 0.0 || fill_factor.is_nan() || fill_factor <= 0.0 {
            return Err("ilu: drop_tol must be >= 0 and fill_factor > 0".into());
        }
        let n = a.nrows;
        let amax = a.vals.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let (mut lp, mut li, mut lv): (Vec<usize>, Vec<usize>, Vec<f64>) = (vec![0], vec![], vec![]);
        let (mut up, mut ui, mut uv): (Vec<usize>, Vec<usize>, Vec<f64>) = (vec![0], vec![], vec![]);
        let mut dinv = vec![0.0; n];
        let mut shifted = 0;
        let mut w = vec![0.0; n];
        let mut used = vec![false; n];
        let mut nz: Vec<usize> = vec![];
        for i in 0..n {
            let (r0, r1) = (a.rowptr[i], a.rowptr[i + 1]);
            let rnorm = a.vals[r0..r1].iter().map(|v| v * v).sum::<f64>().sqrt();
            let tau = drop_tol * rnorm;
            let keep = (fill_factor * (r1 - r0) as f64).ceil().max(1.0) as usize;
            // the lower columns still to eliminate, in increasing order
            let mut lower: BTreeSet<usize> = BTreeSet::new();
            nz.clear();
            for j in a.colidx[r0..r1].iter().copied().chain(std::iter::once(i)) {
                if !used[j] {
                    used[j] = true;
                    nz.push(j);
                    w[j] = 0.0;
                    if j < i {
                        lower.insert(j);
                    }
                }
            }
            for k in r0..r1 {
                w[a.colidx[k]] = a.vals[k];
            }
            while let Some(k) = lower.pop_first() {
                let f = w[k] * dinv[k];
                if f.abs() <= tau {
                    w[k] = 0.0;
                    continue;
                }
                w[k] = f;
                for q in up[k]..up[k + 1] {
                    let j = ui[q];
                    if !used[j] {
                        used[j] = true;
                        nz.push(j);
                        w[j] = 0.0;
                        if j < i {
                            lower.insert(j);
                        }
                    }
                    w[j] -= f * uv[q];
                }
            }
            // drop, then keep the largest entries of each part (ties: lower column)
            let mut lpart: Vec<usize> = nz.iter().copied().filter(|&j| j < i && w[j] != 0.0 && w[j].abs() > tau).collect();
            let mut upart: Vec<usize> = nz.iter().copied().filter(|&j| j > i && w[j] != 0.0 && w[j].abs() > tau).collect();
            for part in [&mut lpart, &mut upart] {
                if part.len() > keep {
                    part.sort_unstable_by(|&p, &q| w[q].abs().total_cmp(&w[p].abs()).then(p.cmp(&q)));
                    part.truncate(keep);
                }
                part.sort_unstable();
            }
            let d = Ilu::pivot(w[i], Ilu::bound(a, i, amax), &mut shifted);
            dinv[i] = 1.0 / d;
            for &j in &lpart {
                li.push(j);
                lv.push(w[j]);
            }
            for &j in &upart {
                ui.push(j);
                uv.push(w[j]);
            }
            for &j in &nz {
                used[j] = false;
                w[j] = 0.0;
            }
            lp.push(li.len());
            up.push(ui.len());
        }
        Ok(Ilu { n, lp, li, lv, up, ui, uv, dinv, shifted, perm: None, moved: 0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lap1d(n: usize, shift: f64, skew: f64) -> Csr {
        let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
        for i in 0..n {
            r.push(i);
            c.push(i);
            v.push(2.0 + shift);
            if i > 0 {
                r.push(i);
                c.push(i - 1);
                v.push(-1.0 - skew);
            }
            if i + 1 < n {
                r.push(i);
                c.push(i + 1);
                v.push(-1.0 + skew);
            }
        }
        Csr::from_triplets(n, n, &r, &c, &v)
    }

    /// On a tridiagonal matrix there is no fill: ILU(0) and ILUT are exact.
    #[test]
    fn exact_on_tridiagonal() {
        let a = lap1d(50, 0.1, 0.3);
        let x: Vec<f64> = (0..50).map(|i| (i as f64 * 0.3).sin()).collect();
        let b = a.matvec(&x).unwrap();
        for f in [Ilu::ilu0(&a).unwrap(), Ilu::ilut(&a, 0.0, 10.0).unwrap()] {
            let mut z = vec![0.0; 50];
            f.apply(&b, &mut z);
            assert!(z.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-12));
            assert_eq!(f.shifted, 0);
        }
    }

    /// A zero pivot is shifted, not a division by zero: the zero block of a
    /// saddle point (no diagonal entry) and an exactly singular matrix.
    #[test]
    fn zero_pivot_is_shifted() {
        let saddle = Csr::from_triplets(3, 3, &[0, 0, 1, 1, 2, 2], &[0, 2, 1, 2, 0, 1], &[2.0, 1.0, 3.0, 1.0, 1.0, 1.0]);
        let singular = Csr::from_triplets(2, 2, &[0, 0, 1, 1], &[0, 1, 0, 1], &[1.0, 1.0, 1.0, 1.0]);
        for (a, shifts, moved) in [(saddle, 0, 1), (singular, 1, 0)] {
            for f in [Ilu::ilu0(&a).unwrap(), Ilu::ilut(&a, 1e-4, 20.0).unwrap()] {
                assert_eq!(f.shifted, shifts);
                assert_eq!(f.moved(), moved);
                let mut z = vec![0.0; a.nrows];
                f.apply(&vec![1.0; a.nrows], &mut z);
                assert!(z.iter().all(|v| v.is_finite()));
            }
        }
    }
}
