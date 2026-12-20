//! What the mesher asks of the geometry.
//!
//! The Delaunay refinement mesher never sees surfaces or curves directly; it
//! asks a [`Domain`] which subdomain holds a point, where a segment first
//! crosses the boundary (and on which *patch*: a piece of the boundary whose
//! triangles get one tag), and for a few points on every patch to start from
//! (Boissonnat and Oudot 2005; Oudot, Rineau and Yvinec 2005; Jamin, Alliez,
//! Yvinec and Boissonnat 2015). skfemx implements it for springrep solids;
//! [`Implicit`] implements it for analytic shapes, for tests.

use crate::predicates::P3;

pub trait Domain {
    /// A box holding the domain.
    fn bbox(&self) -> (P3, P3);
    /// The subdomain holding `p`: 0 outside, 1, 2, … inside.
    fn label(&self, p: &P3) -> u32;
    /// The first crossing of the boundary on the segment from `a` to `b`, and
    /// the patch it lies on.
    fn first_crossing(&self, a: &P3, b: &P3) -> Option<(P3, u32)>;
    /// The patch nearest `p`, a point on (or very near) the boundary.
    fn patch_near(&self, p: &P3) -> u32;
    /// Points on the boundary, with their patches, about `spacing` apart, at
    /// least a few on every connected piece of every patch.
    fn seeds(&self, spacing: f64) -> Vec<(P3, u32)>;
}

/// The first crossing on `a`–`b` of the boundary between where `inside`
/// holds and where it does not, by sampling `n` steps and bisecting.
pub fn bisect_crossing(a: &P3, b: &P3, n: usize, inside: impl Fn(&P3) -> bool) -> Option<P3> {
    let at = |t: f64| [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])];
    let s0 = inside(a);
    let mut t0 = 0.0;
    for k in 1..=n.max(1) {
        let t1 = k as f64 / n.max(1) as f64;
        if inside(&at(t1)) != s0 {
            let (mut lo, mut hi) = (t0, t1);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if inside(&at(mid)) == s0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return Some(at(0.5 * (lo + hi)));
        }
        t0 = t1;
    }
    None
}

/// Points about `spacing` apart: the first of each cluster is kept.
pub fn thin(points: Vec<(P3, u32)>, spacing: f64) -> Vec<(P3, u32)> {
    use std::collections::HashMap;
    if spacing <= 0.0 {
        return points;
    }
    let key = |p: &P3| [0, 1, 2].map(|k| (p[k] / spacing).floor() as i64);
    let mut grid: HashMap<[i64; 3], Vec<P3>> = HashMap::new();
    let mut out = Vec::new();
    for (p, patch) in points {
        let k = key(&p);
        let mut near = false;
        'look: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(v) = grid.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) {
                        if v.iter().any(|q| (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>() < spacing * spacing) {
                            near = true;
                            break 'look;
                        }
                    }
                }
            }
        }
        if !near {
            grid.entry(k).or_default().push(p);
            out.push((p, patch));
        }
    }
    out
}

/// A domain given by a function, negative inside: one subdomain (label 1),
/// one patch (0). Crossings are found by sampling the segment in steps of
/// at most `step`, then bisecting, so features thinner than `step` can be
/// missed.
pub struct Implicit<F: Fn(&P3) -> f64> {
    pub f: F,
    pub lo: P3,
    pub hi: P3,
    pub step: f64,
}

impl<F: Fn(&P3) -> f64> Implicit<F> {
    pub fn new(f: F, lo: P3, hi: P3) -> Implicit<F> {
        let diag = (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f64>().sqrt();
        Implicit { f, lo, hi, step: diag / 400.0 }
    }
}

/// The ball of radius `r` about `c`.
pub fn ball(c: P3, r: f64) -> Implicit<impl Fn(&P3) -> f64> {
    Implicit::new(
        move |p: &P3| ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt() - r,
        [c[0] - r, c[1] - r, c[2] - r],
        [c[0] + r, c[1] + r, c[2] + r],
    )
}

/// The ring torus about the z axis: tube radius `minor` about the circle of
/// radius `major`.
pub fn torus(major: f64, minor: f64) -> Implicit<impl Fn(&P3) -> f64> {
    let e = major + minor;
    Implicit::new(
        move |p: &P3| ((p[0] * p[0] + p[1] * p[1]).sqrt() - major).hypot(p[2]) - minor,
        [-e, -e, -minor],
        [e, e, minor],
    )
}

impl<F: Fn(&P3) -> f64> Domain for Implicit<F> {
    fn bbox(&self) -> (P3, P3) {
        (self.lo, self.hi)
    }

    fn label(&self, p: &P3) -> u32 {
        ((self.f)(p) < 0.0) as u32
    }

    fn first_crossing(&self, a: &P3, b: &P3) -> Option<(P3, u32)> {
        let len = (0..3).map(|k| (b[k] - a[k]).powi(2)).sum::<f64>().sqrt();
        let n = ((len / self.step).ceil() as usize).clamp(2, 100_000);
        bisect_crossing(a, b, n, |p| (self.f)(p) < 0.0).map(|p| (p, 0))
    }

    fn patch_near(&self, _p: &P3) -> u32 {
        0
    }

    fn seeds(&self, spacing: f64) -> Vec<(P3, u32)> {
        // crossings of the grid lines along each axis
        let k = 24usize;
        let mut out = Vec::new();
        for axis in 0..3 {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            for i in 0..k {
                for j in 0..k {
                    let su = self.lo[u] + (self.hi[u] - self.lo[u]) * (i as f64 + 0.5) / k as f64;
                    let sv = self.lo[v] + (self.hi[v] - self.lo[v]) * (j as f64 + 0.5) / k as f64;
                    let mut a = [0.0; 3];
                    a[u] = su;
                    a[v] = sv;
                    a[axis] = self.lo[axis] - 1e-3 * (self.hi[axis] - self.lo[axis]);
                    let mut b = a;
                    b[axis] = self.hi[axis] + 1e-3 * (self.hi[axis] - self.lo[axis]);
                    // every crossing along the line
                    let mut s = a;
                    while let Some((p, patch)) = self.first_crossing(&s, &b) {
                        out.push((p, patch));
                        s = p;
                        s[axis] += 1e-9 * (self.hi[axis] - self.lo[axis]).max(1e-300);
                        if s[axis] >= b[axis] {
                            break;
                        }
                    }
                }
            }
        }
        thin(out, spacing)
    }
}
