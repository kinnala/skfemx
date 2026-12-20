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

    // ---- sharp features (none by default) ----

    /// The corners: points where feature curves end, with the patches around them.
    fn corners(&self) -> Vec<Corner> {
        vec![]
    }
    /// The feature curves: where two patches meet at a crease, or where
    /// differently named faces meet.
    fn curves(&self) -> Vec<FeatureCurve> {
        vec![]
    }
    /// The point of curve `c` at the fraction `f` (0 to 1) of its arc length,
    /// exactly on the curve.
    fn curve_point(&self, _c: u32, _f: f64) -> P3 {
        unreachable!("a domain with curves implements curve_point")
    }
    /// The distance from `p` to the boundary, leaving out the patches in
    /// `exclude` (for the size of protecting balls near thin walls).
    fn distance_to_patches(&self, _p: &P3, _exclude: &[u32]) -> f64 {
        f64::INFINITY
    }
    /// The nearest point of `patch` to `p` (a point near it), for moving a
    /// boundary vertex along its patch; `None` keeps such vertices in place.
    fn project(&self, _p: &P3, _patch: u32) -> Option<P3> {
        None
    }
}

/// A corner of the boundary.
#[derive(Clone, Debug)]
pub struct Corner {
    pub point: P3,
    pub patches: Vec<u32>,
}

/// A feature curve: from corner `start` to corner `end` (the same corner
/// for a closed curve with one corner; none for a closed curve without),
/// bounding `patches`.
#[derive(Clone, Debug)]
pub struct FeatureCurve {
    pub start: Option<u32>,
    pub end: Option<u32>,
    pub closed: bool,
    pub length: f64,
    pub patches: Vec<u32>,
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

    fn project(&self, p: &P3, _patch: u32) -> Option<P3> {
        // Newton steps along the numerical gradient, onto f = 0
        let mut x = *p;
        let h = 1e-7 * (0..3).map(|k| self.hi[k] - self.lo[k]).fold(0.0, f64::max).max(1e-300);
        for _ in 0..8 {
            let f = (self.f)(&x);
            let g: Vec<f64> = (0..3)
                .map(|k| {
                    let (mut a, mut b) = (x, x);
                    a[k] += h;
                    b[k] -= h;
                    ((self.f)(&a) - (self.f)(&b)) / (2.0 * h)
                })
                .collect();
            let g2: f64 = g.iter().map(|v| v * v).sum();
            if g2 == 0.0 {
                return None;
            }
            for k in 0..3 {
                x[k] -= f * g[k] / g2;
            }
            if f.abs() < 1e-14 * h.max(1e-300) / 1e-7 {
                break;
            }
        }
        x.iter().all(|v| v.is_finite()).then_some(x)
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

/// An axis-aligned box with sharp edges and corners, for tests: patches
/// 0–5 are the faces x = lo, x = hi, y = lo, y = hi, z = lo, z = hi.
pub struct BoxDomain {
    pub lo: P3,
    pub hi: P3,
}

impl BoxDomain {
    fn corner(&self, k: usize) -> P3 {
        [0, 1, 2].map(|a| if (k >> a) & 1 == 1 { self.hi[a] } else { self.lo[a] })
    }

    /// The patch of the face on axis `a`, side `s` (0 low, 1 high).
    fn patch(a: usize, s: usize) -> u32 {
        (2 * a + s) as u32
    }

    fn edges(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for k in 0..8usize {
            for a in 0..3 {
                if (k >> a) & 1 == 0 {
                    out.push((k, k | (1 << a)));
                }
            }
        }
        out
    }
}

impl Domain for BoxDomain {
    fn bbox(&self) -> (P3, P3) {
        (self.lo, self.hi)
    }

    fn label(&self, p: &P3) -> u32 {
        (0..3).all(|a| p[a] > self.lo[a] && p[a] < self.hi[a]) as u32
    }

    fn first_crossing(&self, a: &P3, b: &P3) -> Option<(P3, u32)> {
        // the first t in (0, 1] where the segment passes a face of the box
        let inside0 = self.label(a) == 1;
        let mut best: Option<(f64, u32)> = None;
        for ax in 0..3 {
            for (s, v) in [(0, self.lo[ax]), (1, self.hi[ax])] {
                let d = b[ax] - a[ax];
                if d == 0.0 {
                    continue;
                }
                let t = (v - a[ax]) / d;
                if !(t > 0.0 && t <= 1.0) {
                    continue;
                }
                let p = [0, 1, 2].map(|k| a[k] + t * (b[k] - a[k]));
                let on = (0..3).all(|k| k == ax || (p[k] >= self.lo[k] && p[k] <= self.hi[k]));
                if on && best.is_none_or(|(bt, _)| t < bt) {
                    best = Some((t, BoxDomain::patch(ax, s)));
                }
            }
        }
        let _ = inside0;
        best.map(|(t, patch)| {
            let mut p = [0, 1, 2].map(|k| a[k] + t * (b[k] - a[k]));
            let ax = patch as usize / 2;
            p[ax] = if patch % 2 == 0 { self.lo[ax] } else { self.hi[ax] };
            (p, patch)
        })
    }

    fn patch_near(&self, p: &P3) -> u32 {
        let mut best = (f64::INFINITY, 0);
        for a in 0..3 {
            for (s, v) in [(0, self.lo[a]), (1, self.hi[a])] {
                let d = (p[a] - v).abs();
                if d < best.0 {
                    best = (d, BoxDomain::patch(a, s));
                }
            }
        }
        best.1
    }

    fn seeds(&self, spacing: f64) -> Vec<(P3, u32)> {
        let mut out = Vec::new();
        for a in 0..3 {
            let (u, v) = ((a + 1) % 3, (a + 2) % 3);
            let nu = (((self.hi[u] - self.lo[u]) / spacing).ceil() as usize).max(2);
            let nv = (((self.hi[v] - self.lo[v]) / spacing).ceil() as usize).max(2);
            for s in 0..2 {
                for i in 0..nu {
                    for j in 0..nv {
                        let mut p = [0.0; 3];
                        p[a] = if s == 0 { self.lo[a] } else { self.hi[a] };
                        p[u] = self.lo[u] + (self.hi[u] - self.lo[u]) * (i as f64 + 0.5) / nu as f64;
                        p[v] = self.lo[v] + (self.hi[v] - self.lo[v]) * (j as f64 + 0.5) / nv as f64;
                        out.push((p, BoxDomain::patch(a, s)));
                    }
                }
            }
        }
        out
    }

    fn corners(&self) -> Vec<Corner> {
        (0..8)
            .map(|k| Corner {
                point: self.corner(k),
                patches: (0..3).map(|a| BoxDomain::patch(a, (k >> a) & 1)).collect(),
            })
            .collect()
    }

    fn curves(&self) -> Vec<FeatureCurve> {
        self.edges()
            .into_iter()
            .map(|(i, j)| {
                let ax = (i ^ j).trailing_zeros() as usize;
                let patches = (0..3).filter(|&a| a != ax).map(|a| BoxDomain::patch(a, (i >> a) & 1)).collect();
                FeatureCurve {
                    start: Some(i as u32),
                    end: Some(j as u32),
                    closed: false,
                    length: self.hi[ax] - self.lo[ax],
                    patches,
                }
            })
            .collect()
    }

    fn curve_point(&self, c: u32, f: f64) -> P3 {
        let (i, j) = self.edges()[c as usize];
        let (a, b) = (self.corner(i), self.corner(j));
        [0, 1, 2].map(|k| a[k] + f * (b[k] - a[k]))
    }

    fn project(&self, p: &P3, patch: u32) -> Option<P3> {
        let (a, side) = (patch as usize / 2, patch % 2);
        let mut q = *p;
        q[a] = if side == 0 { self.lo[a] } else { self.hi[a] };
        for k in 0..3 {
            if k != a {
                q[k] = q[k].clamp(self.lo[k], self.hi[k]);
            }
        }
        Some(q)
    }

    fn distance_to_patches(&self, p: &P3, exclude: &[u32]) -> f64 {
        let mut d = f64::INFINITY;
        for a in 0..3 {
            for (s, v) in [(0, self.lo[a]), (1, self.hi[a])] {
                if exclude.contains(&BoxDomain::patch(a, s)) {
                    continue;
                }
                // distance to the face rectangle
                let mut q = *p;
                q[a] = v;
                for k in 0..3 {
                    if k != a {
                        q[k] = q[k].clamp(self.lo[k], self.hi[k]);
                    }
                }
                d = d.min((0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>().sqrt());
            }
        }
        d
    }
}
