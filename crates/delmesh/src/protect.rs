//! Protecting balls along sharp features.
//!
//! Delaunay refinement alone does not recover sharp edges and corners. The
//! remedy of Cheng, Dey and Ramos (2007) and Dey and Levine (2009, *DelPSC*),
//! as used by Jamin et al. (2015), and described in Cheng, Dey and Shewchuk
//! (2012, *Delaunay Mesh Generation*, the chapters on piecewise smooth
//! complexes), is to cover every corner and feature curve with balls,
//! inserted as weighted points (weight r²) before anything else. When
//! consecutive balls on a curve overlap and other balls stay apart, the
//! regular triangulation joins consecutive centres by an edge, which the
//! later refinement never destroys, since no refinement point is inserted
//! inside a ball.
//!
//! Placement, as implemented here:
//!
//! * a spacing function along each curve: the smallest of the size asked,
//!   half the distance to other features and to the faces the curve does not
//!   bound, and half the curvature radius, all times `scale`; made
//!   1/2-Lipschitz along the arc and pinned to the corners' spacing at the
//!   ends, so that consecutive gaps differ by less than about 1.5;
//! * centres where the integral of 1/spacing reaches whole numbers;
//! * radius 0.55 times the larger neighbouring gap: consecutive balls overlap
//!   and neither holds the other's centre;
//! * a check of every pair of balls that are not neighbours: apart, or, for
//!   two balls next to one corner, neither holding the other's centre. The
//!   spacing is halved where a pair fails, and the balls placed again.

use std::collections::HashMap;

use crate::domain::Domain;
use crate::predicates::P3;
use crate::size::SizeField;

/// Where a protecting ball sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feature {
    Corner(u32),
    Curve(u32),
}

#[derive(Clone, Debug)]
pub struct Ball {
    pub c: P3,
    pub r: f64,
    pub at: Feature,
}

#[derive(Clone, Debug, Default)]
pub struct Protection {
    pub balls: Vec<Ball>,
    /// For each curve, its balls in order (corner balls at the ends; the
    /// first repeated at the end for a closed curve).
    pub chains: Vec<Vec<usize>>,
    /// The patches each curve bounds, and those around each corner.
    pub curve_patches: Vec<Vec<u32>>,
    pub corner_patches: Vec<Vec<u32>>,
    pub rounds: usize,
}

fn dist(a: &P3, b: &P3) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}

/// A grid of points for nearest-point queries.
struct PointGrid {
    cell: f64,
    map: HashMap<[i64; 3], Vec<(P3, u32)>>,
}

impl PointGrid {
    fn new(cell: f64) -> PointGrid {
        PointGrid { cell, map: HashMap::new() }
    }

    fn key(&self, p: &P3) -> [i64; 3] {
        p.map(|x| (x / self.cell).floor() as i64)
    }

    fn add(&mut self, p: P3, tag: u32) {
        let k = self.key(&p);
        self.map.entry(k).or_default().push((p, tag));
    }

    /// The distance to the nearest point accepted by `keep`, searching rings
    /// out to `limit`.
    fn nearest(&self, p: &P3, limit: f64, keep: impl Fn(&P3, u32) -> bool) -> f64 {
        let k = self.key(p);
        let rings = ((limit / self.cell).ceil() as i64).clamp(1, 64);
        let mut best = f64::INFINITY;
        for ring in 0..=rings {
            if best <= (ring as f64 - 1.0) * self.cell {
                break;
            }
            for dx in -ring..=ring {
                for dy in -ring..=ring {
                    for dz in -ring..=ring {
                        if dx.abs().max(dy.abs()).max(dz.abs()) != ring {
                            continue;
                        }
                        if let Some(v) = self.map.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) {
                            for (q, t) in v {
                                if keep(q, *t) {
                                    best = best.min(dist(p, q));
                                }
                            }
                        }
                    }
                }
            }
        }
        best
    }
}

struct Sampled {
    /// (arc fraction, arc length, point)
    pts: Vec<(f64, f64, P3)>,
}

/// Protecting balls for the corners and curves of `dom`.
pub fn protect<D: Domain>(dom: &D, size: &SizeField, scale: f64) -> Protection {
    let corners = dom.corners();
    let curves = dom.curves();
    let mut out = Protection {
        curve_patches: curves.iter().map(|c| c.patches.clone()).collect(),
        corner_patches: corners.iter().map(|c| c.patches.clone()).collect(),
        ..Protection::default()
    };
    if curves.is_empty() {
        return out;
    }
    let (lo, hi) = dom.bbox();
    let diag = dist(&lo, &hi);
    let h0 = size.uniform.min(diag / 20.0).max(1e-12 * diag);
    let step = h0 / 8.0;

    // dense samples of every curve, and a grid over them
    let mut sampled = Vec::with_capacity(curves.len());
    let mut grid = PointGrid::new((4.0 * step).max(1e-12));
    for (ci, c) in curves.iter().enumerate() {
        let n = ((c.length / step).ceil() as usize).clamp(16, 4000);
        let mut pts = Vec::with_capacity(n + 1);
        let mut s = 0.0;
        let mut prev: Option<P3> = None;
        for i in 0..=n {
            let f = i as f64 / n as f64;
            let p = dom.curve_point(ci as u32, f);
            if let Some(q) = prev {
                s += dist(&p, &q);
            }
            prev = Some(p);
            pts.push((f, s, p));
            grid.add(p, ci as u32);
        }
        sampled.push(Sampled { pts });
    }
    // curves through each corner
    let mut at_corner: Vec<Vec<u32>> = vec![Vec::new(); corners.len()];
    for (ci, c) in curves.iter().enumerate() {
        for v in [c.start, c.end].into_iter().flatten() {
            if !at_corner[v as usize].contains(&(ci as u32)) {
                at_corner[v as usize].push(ci as u32);
            }
        }
    }
    let shares = |a: u32, b: u32| -> Option<u32> {
        let (ca, cb) = (&curves[a as usize], &curves[b as usize]);
        [ca.start, ca.end].into_iter().flatten().find(|v| [cb.start, cb.end].contains(&Some(*v)))
    };

    // the spacing each curve's samples ask for, before scaling
    let mut dmax: Vec<Vec<f64>> = Vec::with_capacity(curves.len());
    for (ci, c) in curves.iter().enumerate() {
        let pts = &sampled[ci].pts;
        let n = pts.len();
        let every = (n / 48).max(1);
        let mut d = vec![0.0; n];
        let mut patch_d = f64::INFINITY;
        // faces that meet the curve only at its end corners are the corner balls' business
        let mut exclude = c.patches.clone();
        for v in [c.start, c.end].into_iter().flatten() {
            exclude.extend(&corners[v as usize].patches);
        }
        for (j, &(_, s, p)) in pts.iter().enumerate() {
            let mut v = size.at(&p);
            // other features: leaving out the stretch of an adjacent curve near the shared corner
            let near = grid.nearest(&p, v.min(diag), |q, t| {
                if t == ci as u32 {
                    return false;
                }
                match shares(ci as u32, t) {
                    Some(corner) => {
                        let w = corners[corner as usize].point;
                        dist(q, &w) > 2.0 * dist(&p, &w) + 1e-12 * diag
                    }
                    None => true,
                }
            });
            v = v.min(0.5 * near);
            if j % every == 0 {
                patch_d = dom.distance_to_patches(&p, &exclude);
            }
            v = v.min(0.5 * patch_d);
            // curvature: the turn between neighbouring chords
            if j > 0 && j + 1 < n {
                let (a, b, e) = (pts[j - 1].2, p, pts[j + 1].2);
                let u = [0, 1, 2].map(|k| b[k] - a[k]);
                let w = [0, 1, 2].map(|k| e[k] - b[k]);
                let (lu, lw) = (dist(&a, &b), dist(&b, &e));
                if lu > 0.0 && lw > 0.0 {
                    let cos = ((0..3).map(|k| u[k] * w[k]).sum::<f64>() / (lu * lw)).clamp(-1.0, 1.0);
                    let turn = cos.acos();
                    if turn > 1e-9 {
                        v = v.min(0.5 * 0.5 * (lu + lw) / turn);
                    }
                }
            }
            let _ = s;
            d[j] = v.max(1e-4 * h0);
        }
        dmax.push(d);
    }
    // corners' spacing
    let mut dcorner: Vec<f64> = corners
        .iter()
        .enumerate()
        .map(|(vi, v)| {
            let mut d = size.at(&v.point);
            for &ci in &at_corner[vi] {
                d = d.min(curves[ci as usize].length / 3.0);
            }
            let near = grid.nearest(&v.point, d.min(diag), |_, t| !at_corner[vi].contains(&t));
            d = d.min(0.5 * near);
            d.min(0.5 * dom.distance_to_patches(&v.point, &v.patches)).max(1e-4 * h0)
        })
        .collect();

    let mut factor: Vec<Vec<f64>> = dmax.iter().map(|d| vec![1.0; d.len()]).collect();
    let mut cfactor = vec![1.0; corners.len()];
    for round in 0..12 {
        out.rounds = round + 1;
        let exact = |c: u32, f: f64| dom.curve_point(c, f);
        let (balls, chains) = place(&curves, &sampled, &dmax, &factor, &dcorner, &cfactor, &corners, scale, &exact);
        let bad = check(&balls, &chains, diag);
        if bad.is_empty() || round == 11 {
            out.balls = balls;
            out.chains = chains;
            return out;
        }
        // halve the spacing where balls collide
        for b in bad {
            let ball = &balls[b];
            match ball.at {
                Feature::Corner(v) => cfactor[v as usize] *= 0.5,
                Feature::Curve(ci) => {
                    for (j, &(_, _, p)) in sampled[ci as usize].pts.iter().enumerate() {
                        if dist(&p, &ball.c) <= 2.0 * ball.r {
                            factor[ci as usize][j] *= 0.5;
                        }
                    }
                }
            }
        }
    }
    let _ = &mut dcorner;
    out
}

#[allow(clippy::too_many_arguments)]
fn place(
    curves: &[crate::domain::FeatureCurve],
    sampled: &[Sampled],
    dmax: &[Vec<f64>],
    factor: &[Vec<f64>],
    dcorner: &[f64],
    cfactor: &[f64],
    corners: &[crate::domain::Corner],
    scale: f64,
    exact: &dyn Fn(u32, f64) -> P3,
) -> (Vec<Ball>, Vec<Vec<usize>>) {
    let mut balls: Vec<Ball> = Vec::new();
    // corner balls first; radii set once the curves are placed
    let mut corner_ball = vec![usize::MAX; corners.len()];
    let mut corner_gap = vec![0.0f64; corners.len()];
    for (vi, v) in corners.iter().enumerate() {
        corner_ball[vi] = balls.len();
        balls.push(Ball { c: v.point, r: 0.0, at: Feature::Corner(vi as u32) });
    }
    let dc = |v: u32| scale * dcorner[v as usize] * cfactor[v as usize];
    let mut chains = Vec::with_capacity(curves.len());
    for (ci, c) in curves.iter().enumerate() {
        let pts = &sampled[ci].pts;
        let n = pts.len();
        let mut phi: Vec<f64> = (0..n).map(|j| scale * dmax[ci][j] * factor[ci][j]).collect();
        // pinned to the corners' spacing, and 1/2-Lipschitz along the arc
        if let Some(v) = c.start {
            phi[0] = phi[0].min(dc(v));
        }
        if let Some(v) = c.end {
            phi[n - 1] = phi[n - 1].min(dc(v));
        }
        let passes = if c.closed && c.start.is_none() { 2 } else { 1 };
        for _ in 0..passes {
            for j in 1..n {
                phi[j] = phi[j].min(phi[j - 1] + 0.5 * (pts[j].1 - pts[j - 1].1));
            }
            for j in (0..n - 1).rev() {
                phi[j] = phi[j].min(phi[j + 1] + 0.5 * (pts[j + 1].1 - pts[j].1));
            }
            if c.closed && c.start.is_none() {
                let m = phi[0].min(phi[n - 1]);
                phi[0] = m;
                phi[n - 1] = m;
            }
        }
        // centres where the integral of 1/phi passes whole numbers
        let mut integral = vec![0.0; n];
        for j in 1..n {
            let ds = pts[j].1 - pts[j - 1].1;
            integral[j] = integral[j - 1] + 0.5 * ds * (1.0 / phi[j] + 1.0 / phi[j - 1]);
        }
        let total = integral[n - 1];
        let min_segments = if c.closed { 3 } else { 1 };
        let segs = (total.round() as usize).clamp(min_segments, 100_000);
        let mut chain = Vec::with_capacity(segs + 1);
        let at_frac = |target: f64| {
            let j = integral.partition_point(|&x| x < target).clamp(1, n - 1);
            let (a, b) = (integral[j - 1], integral[j]);
            let t = if b > a { (target - a) / (b - a) } else { 0.0 };
            pts[j - 1].0 + t * (pts[j].0 - pts[j - 1].0)
        };
        let first_inner = if c.start.is_some() { 1 } else { 0 };
        if let Some(v) = c.start {
            chain.push(corner_ball[v as usize]);
        }
        for k in first_inner..segs {
            let f = at_frac(total * k as f64 / segs as f64);
            let p = exact(ci as u32, f);
            chain.push(balls.len());
            balls.push(Ball { c: p, r: 0.0, at: Feature::Curve(ci as u32) });
        }
        match (c.end, c.closed) {
            (Some(v), _) => chain.push(corner_ball[v as usize]),
            (None, true) => chain.push(chain[0]),
            (None, false) => {}
        }
        chains.push(chain);
    }
    // radii: 0.55 times the larger neighbouring gap; corners take their curves' first gaps
    for chain in &chains {
        for w in 0..chain.len() {
            let (b, _) = (chain[w], ());
            let mut g: f64 = 0.0;
            if w > 0 {
                g = g.max(dist(&balls[chain[w - 1]].c, &balls[b].c));
            }
            if w + 1 < chain.len() {
                g = g.max(dist(&balls[chain[w + 1]].c, &balls[b].c));
            }
            match balls[b].at {
                Feature::Corner(v) => corner_gap[v as usize] = corner_gap[v as usize].max(g),
                Feature::Curve(_) => balls[b].r = balls[b].r.max(0.55 * g),
            }
        }
    }
    for (vi, &bi) in corner_ball.iter().enumerate() {
        balls[bi].r = 0.55 * corner_gap[vi];
    }
    // corners on no curve (cannot happen from a feature graph) get no ball
    let keep: Vec<bool> = balls.iter().map(|b| b.r > 0.0).collect();
    if keep.iter().all(|&k| k) {
        return (balls, chains);
    }
    let mut map = vec![usize::MAX; balls.len()];
    let mut kept = Vec::new();
    for (i, b) in balls.into_iter().enumerate() {
        if keep[i] {
            map[i] = kept.len();
            kept.push(b);
        }
    }
    let chains = chains.into_iter().map(|ch| ch.into_iter().map(|i| map[i]).collect()).collect();
    (kept, chains)
}

/// The balls that collide with a ball they should stay apart from.
fn check(balls: &[Ball], chains: &[Vec<usize>], diag: f64) -> Vec<usize> {
    use std::collections::BTreeSet;
    let mut adjacent: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut corner_nbrs: HashMap<usize, Vec<usize>> = HashMap::new();
    for ch in chains {
        for w in ch.windows(2) {
            adjacent.insert((w[0].min(w[1]), w[0].max(w[1])));
            for (a, b) in [(w[0], w[1]), (w[1], w[0])] {
                if matches!(balls[a].at, Feature::Corner(_)) {
                    corner_nbrs.entry(a).or_default().push(b);
                }
            }
        }
    }
    let mut share_corner: BTreeSet<(usize, usize)> = BTreeSet::new();
    for nbrs in corner_nbrs.values() {
        for &a in nbrs {
            for &b in nbrs {
                if a < b {
                    share_corner.insert((a, b));
                }
            }
        }
    }
    let rmax = balls.iter().map(|b| b.r).fold(0.0, f64::max).max(1e-12 * diag);
    let mut grid = PointGrid::new(2.0 * rmax);
    for (i, b) in balls.iter().enumerate() {
        grid.add(b.c, i as u32);
    }
    let mut bad = BTreeSet::new();
    for (i, a) in balls.iter().enumerate() {
        let k = grid.key(&a.c);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(v) = grid.map.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) else { continue };
                    for &(_, j) in v {
                        let j = j as usize;
                        if j <= i || adjacent.contains(&(i, j)) {
                            continue;
                        }
                        let b = &balls[j];
                        let d = dist(&a.c, &b.c);
                        let ok = if share_corner.contains(&(i, j)) { d > a.r.max(b.r) } else { d >= a.r + b.r };
                        if !ok {
                            bad.insert(i);
                            bad.insert(j);
                        }
                    }
                }
            }
        }
    }
    bad.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::BoxDomain;

    #[test]
    fn box_edges_are_covered() {
        let dom = BoxDomain { lo: [0.0; 3], hi: [2.0, 1.0, 0.5] };
        let p = protect(&dom, &SizeField::uniform(0.2), 1.0);
        assert_eq!(p.chains.len(), 12);
        assert!(check(&p.balls, &p.chains, 3.0).is_empty());
        for ch in &p.chains {
            // consecutive balls overlap, and neither holds the other's centre
            for w in ch.windows(2) {
                let (a, b) = (&p.balls[w[0]], &p.balls[w[1]]);
                let d = dist(&a.c, &b.c);
                assert!(d < a.r + b.r && d > a.r.max(b.r), "{d} {} {}", a.r, b.r);
                assert!(d <= 0.2 * 1.01 + 1e-12, "gaps follow the size");
            }
        }
        // the 0.5-long edges are cut finer near the corners than the size alone asks
        assert!(p.balls.iter().all(|b| b.r > 0.0));
    }

    #[test]
    fn closeness_shrinks_the_balls() {
        // a thin box: the balls must stay clear of the opposite face
        let dom = BoxDomain { lo: [0.0; 3], hi: [2.0, 2.0, 0.05] };
        let p = protect(&dom, &SizeField::uniform(0.5), 1.0);
        let rmax = p.balls.iter().map(|b| b.r).fold(0.0, f64::max);
        assert!(rmax < 0.05, "{rmax}");
        assert!(check(&p.balls, &p.chains, 3.0).is_empty());
    }
}
