//! A plane curve's parallel at a distance on one side: the curve moved along its normal, with the
//! loops it makes where it moves past the curve's radius of curvature cut away where it crosses
//! itself (Farouki and Neff 1990; T. Maekawa, "An overview of offset curves and surfaces",
//! Computer-Aided Design 31, 1999, §2). What is left is the set of points exactly that far from the
//! curve on that side, as ranges of the curve's own parameter.
//!
//! The parallel `q = p + d·n` runs `q′ = p′·(1 − d·k)`, `k` the curvature toward its side, so it
//! has a cusp exactly where `d·k = 1` and runs backwards between two cusps. The cusps are the roots
//! of `d·k − 1`, found on the exact curvature to rounding. Between each pair of cusps the parallel
//! makes a swallowtail, whose crossing is found by Newton's method on `q(a) = q(b)` from starts
//! bracketed either side of the pair; crossings of parts of the parallel far apart along the curve
//! (where distant parts of the curve come within `d` of each other) are found from where the
//! parallel's polyline crosses itself, and refined the same way. A piece between two crossings is
//! kept exactly where its middle lies at least `d` from the curve, by the exact nearest point.

use crate::{
    error::{Error, Result},
    math::Vec2,
};

/// A plane curve: its point, first and second derivative at a parameter, over `start..end`. A
/// closed curve runs on past `end` from `start`, its period `end − start`.
pub(crate) struct Stretch<'a> {
    pub eval: &'a dyn Fn(f64) -> (Vec2, Vec2, Vec2),
    pub start: f64,
    pub end: f64,
    pub closed: bool,
    /// The parameters where the curve may lose smoothness (a spline's knots), where its curvature
    /// may jump.
    pub breaks: &'a [f64],
}

/// Samples along the curve where the parallel is searched for crossings.
const SAMPLES: usize = 4096;

/// Samples along the curve where the curvature is searched for cusps.
const BEND_SAMPLES: usize = 512;

impl Stretch<'_> {
    fn span(&self) -> f64 {
        self.end - self.start
    }

    fn at(&self, u: f64) -> (Vec2, Vec2, Vec2) {
        if self.closed {
            (self.eval)(self.start + (u - self.start).rem_euclid(self.span()))
        } else {
            (self.eval)(u)
        }
    }

    /// The parallel's point at `u` and its derivative, `p′·(1 − d·k)` with `k` the curvature
    /// toward `side` (+1 the left of the curve's direction, −1 its right): it runs backwards
    /// where `d·k > 1`.
    pub(crate) fn parallel(&self, u: f64, side: f64, d: f64) -> (Vec2, Vec2) {
        let (p, dp, ddp) = self.at(u);
        let n = dp.perp() * (side / dp.norm());
        let k = n.dot(ddp) / dp.dot(dp);
        (p + n * d, dp * (1.0 - d * k))
    }

    /// The signed curvature toward `side` at `u`.
    fn bend(&self, u: f64, side: f64) -> f64 {
        let (_, dp, ddp) = self.at(u);
        let n = dp.perp() * (side / dp.norm());
        n.dot(ddp) / dp.dot(dp)
    }

    /// The sample parameters over the curve: `n` even steps, and each break.
    fn samples(&self, n: usize, extra: &[f64]) -> Vec<f64> {
        let step = self.span() / n as f64;
        let last = if self.closed { n - 1 } else { n };
        let mut us: Vec<f64> = (0..=last).map(|i| self.start + step * i as f64).collect();
        us.extend(
            self.breaks
                .iter()
                .chain(extra)
                .copied()
                .filter(|&b| b > self.start && b < self.end),
        );
        us.sort_by(f64::total_cmp);
        us.dedup_by(|a, b| (*a - *b).abs() <= 1e-14 * self.span());
        us
    }

    /// Where the parallel at `d` on `side` has a cusp: the roots of `d·k − 1`, in order. Each
    /// sign change between samples is closed down by bisection to rounding; a sampled extreme of
    /// `d·k` that stays on one side of 1 between its neighbours is refined by golden-section search,
    /// and where it passes 1 the two roots either side of it are found the same way, so a pair of
    /// cusps closer together than the samples is not missed.
    pub(crate) fn cusps(&self, side: f64, d: f64) -> Vec<f64> {
        let g = |u: f64| d * self.bend(u, side) - 1.0;
        let us = self.samples(BEND_SAMPLES, &[]);
        let mut us = us;
        if self.closed {
            us.push(self.end);
        }
        let gs: Vec<f64> = us.iter().map(|&u| g(u)).collect();
        let root = |mut lo: f64, mut hi: f64| {
            let up = g(lo) <= 0.0;
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if mid <= lo || mid >= hi {
                    break;
                }
                if (g(mid) <= 0.0) == up {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        };
        let mut out = Vec::new();
        for i in 0..us.len() - 1 {
            if (gs[i] <= 0.0) != (gs[i + 1] <= 0.0) {
                out.push(root(us[i], us[i + 1]));
            }
        }
        // Extremes between samples whose neighbours lie on its own side of the root.
        // Of a closed curve the last sample is the first a period on.
        let m = if self.closed { us.len() - 1 } else { us.len() };
        for i in 0..m {
            let (prev, next) = if self.closed {
                ((i + m - 1) % m, (i + 1) % m)
            } else if i > 0 && i + 1 < m {
                (i - 1, i + 1)
            } else {
                continue;
            };
            let (a, b, c) = (gs[prev], gs[i], gs[next]);
            let peak = b >= a && b >= c && b <= 0.0;
            let dip = b <= a && b <= c && b > 0.0;
            if !(peak || dip) {
                continue;
            }
            let (mut lo, mut hi) = (
                us[i] - (us[i] - us[prev]).rem_euclid(self.span()),
                us[i] + (us[next] - us[i]).rem_euclid(self.span()),
            );
            if !self.closed {
                (lo, hi) = (us[prev], us[next]);
            }
            let (l0, h0) = (lo, hi);
            // Golden-section search for the extreme.
            let sign = if peak { 1.0 } else { -1.0 };
            let r = 0.5 * (5f64.sqrt() - 1.0);
            let (mut x1, mut x2) = (hi - r * (hi - lo), lo + r * (hi - lo));
            let (mut f1, mut f2) = (sign * g(x1), sign * g(x2));
            for _ in 0..100 {
                if f1 > f2 {
                    hi = x2;
                    (x2, f2) = (x1, f1);
                    x1 = hi - r * (hi - lo);
                    f1 = sign * g(x1);
                } else {
                    lo = x1;
                    (x1, f1) = (x2, f2);
                    x2 = lo + r * (hi - lo);
                    f2 = sign * g(x2);
                }
                if hi - lo <= 1e-15 * self.span() {
                    break;
                }
            }
            let m = 0.5 * (lo + hi);
            if (g(m) <= 0.0) != (b <= 0.0) {
                out.push(root(l0, m));
                out.push(root(m, h0));
            }
        }
        let mut out: Vec<f64> = out
            .into_iter()
            .map(|u| {
                if self.closed {
                    self.start + (u - self.start).rem_euclid(self.span())
                } else {
                    u
                }
            })
            .collect();
        out.sort_by(f64::total_cmp);
        out.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * self.span());
        out
    }

    /// The least distance from `p` to the curve: Newton steps on `(q − p)·q′ = 0` from the
    /// nearest sample, kept within its neighbours, and the curve's ends where it has them.
    fn distance(&self, p: Vec2) -> f64 {
        let us = self.samples(SAMPLES, &[]);
        let mut best = (f64::INFINITY, 0usize);
        for (i, &u) in us.iter().enumerate() {
            let dist = self.at(u).0.dist(p);
            if dist < best.0 {
                best = (dist, i);
            }
        }
        let i = best.1;
        let lo = if i > 0 {
            us[i - 1]
        } else if self.closed {
            us[i] - self.span() / SAMPLES as f64
        } else {
            us[i]
        };
        let hi = if i + 1 < us.len() {
            us[i + 1]
        } else if self.closed {
            us[i] + self.span() / SAMPLES as f64
        } else {
            us[i]
        };
        let mut u = us[i];
        for _ in 0..50 {
            let (q, dq, ddq) = self.at(u);
            let g = (q - p).dot(dq);
            let dg = dq.dot(dq) + (q - p).dot(ddq);
            if dg <= 0.0 {
                break;
            }
            let next = (u - g / dg).clamp(lo, hi);
            if (next - u).abs() <= 1e-15 * self.span() {
                u = next;
                break;
            }
            u = next;
        }
        best.0.min(self.at(u).0.dist(p))
    }

    fn wrap(&self, u: f64) -> f64 {
        if self.closed {
            self.start + (u - self.start).rem_euclid(self.span())
        } else {
            u
        }
    }

    /// How far apart parameters `a` and `b` are along the curve, round it where it is closed.
    fn apart(&self, a: f64, b: f64) -> f64 {
        if self.closed {
            circular(a - b, self.span())
        } else {
            (a - b).abs()
        }
    }
}

/// Whether the parallel of `curve` at `d` on `side`, which has no cusp, crosses itself where parts
/// of it far apart along the curve meet. `false` where it has a cusp: it folds, which is found
/// apart.
pub(crate) fn crosses_far(curve: &Stretch, side: f64, d: f64) -> Result<bool> {
    Ok(!far_pairs(curve, side, d)?.is_empty())
}

/// Where the parallel of `curve` at `d` on `side`, which has no cusp, crosses itself where parts
/// of it far apart along the curve meet: each crossing's two parameters `(a, b)`, `a < b` on an
/// open curve. None where it has a cusp: it folds, and is trimmed whole ([`trimmed`]).
pub(crate) fn far_pairs(curve: &Stretch, side: f64, d: f64) -> Result<Vec<(f64, f64)>> {
    let cusps = curve.cusps(side, d);
    if !cusps.is_empty() {
        return Ok(Vec::new());
    }
    far_crossings(curve, side, d, &cusps)
}

/// The parallel of `curve` at distance `d` on `side`, trimmed: chains of parameter ranges, each
/// range a piece of the parallel run the way the curve runs, consecutive pieces meeting where the
/// parallel crosses itself. Of a closed curve each chain closes, the last piece ending where the
/// first starts, and a chain of one range a whole period long is the whole parallel; no chain is
/// left where the curve is everywhere nearer than `d` to the other side. Of an open curve there is
/// one chain, from its start to its end; an error where either end's parallel is cut away, or a
/// piece is left apart from the chain.
pub(crate) fn trimmed(curve: &Stretch, side: f64, d: f64) -> Result<Vec<Vec<(f64, f64)>>> {
    let span = curve.span();
    let cusps = curve.cusps(side, d);
    let mut cuts: Vec<f64> = Vec::new();
    let add = |cuts: &mut Vec<f64>, u: f64| {
        let u = curve.wrap(u);
        if !cuts.iter().any(|&c| curve.apart(c, u) <= 1e-9 * span) {
            cuts.push(u);
        }
    };
    for (a, b) in swallowtails(curve, side, d, &cusps) {
        add(&mut cuts, a);
        add(&mut cuts, b);
    }
    for (a, b) in far_crossings(curve, side, d, &cusps)? {
        add(&mut cuts, a);
        add(&mut cuts, b);
    }
    if !curve.closed {
        cuts.retain(|&c| c > curve.start + 1e-12 * span && c < curve.end - 1e-12 * span);
    }
    // Whether the parallel runs backwards anywhere inside `(u0, u1)`.
    let backwards = |u0: f64, u1: f64| {
        cusps.iter().any(|&c| {
            [c, c + span, c - span]
                .iter()
                .any(|&x| x > u0 + 1e-12 * span && x < u1 - 1e-12 * span)
        })
    };
    if cuts.is_empty() {
        // An open stretch's parallel that folds but crosses itself nowhere along it has the
        // crossing of its swallowtail past an end: there it is cut away by the curve beyond.
        if !cusps.is_empty() {
            return Err(Error::Unsupported(if curve.closed {
                "a parallel curve that folds without crossing itself".into()
            } else {
                "a parallel curve cut away at an end of the stretch it is of".into()
            }));
        }
        return Ok(vec![vec![(curve.start, curve.end)]]);
    }
    cuts.sort_by(f64::total_cmp);
    let mut pieces: Vec<(f64, f64)> = Vec::new();
    if curve.closed {
        for k in 0..cuts.len() {
            let u1 = if k + 1 < cuts.len() {
                cuts[k + 1]
            } else {
                cuts[0] + span
            };
            pieces.push((cuts[k], u1));
        }
    } else {
        let mut at = curve.start;
        for &c in &cuts {
            pieces.push((at, c));
            at = c;
        }
        pieces.push((at, curve.end));
    }
    let mut kept: Vec<(f64, f64)> = Vec::new();
    let near = |u: f64| curve.distance(curve.parallel(u, side, d).0) < d * (1.0 - 1e-6);
    for (k, &(u0, u1)) in pieces.iter().enumerate() {
        if near(0.5 * (u0 + u1)) {
            if !curve.closed && (k == 0 || k + 1 == pieces.len()) {
                return Err(Error::Unsupported(
                    "a parallel curve cut away at an end of the stretch it is of".into(),
                ));
            }
            continue;
        }
        if backwards(u0, u1) {
            return Err(Error::Unsupported(
                "a parallel curve whose trimmed piece folds".into(),
            ));
        }
        kept.push((u0, u1));
    }
    let end = |r: (f64, f64)| curve.parallel(r.1, side, d).0;
    let start = |r: (f64, f64)| curve.parallel(r.0, side, d).0;
    let close = |p: Vec2, q: Vec2| p.dist(q) <= 1e-6 * (1.0 + d);
    let mut chains = Vec::new();
    let mut left = kept;
    if !curve.closed {
        // The chain from the stretch's start, each piece to the one starting where it ends.
        let first = left.remove(0);
        let mut chain = vec![first];
        while chain.last().expect("a piece").1 < curve.end {
            let at = end(*chain.last().expect("a piece"));
            let Some(next) = left.iter().position(|&r| close(start(r), at)) else {
                return Err(Error::Unsupported(
                    "a trimmed parallel curve whose pieces do not close".into(),
                ));
            };
            chain.push(left.remove(next));
        }
        if !left.is_empty() {
            return Err(Error::Unsupported(
                "a trimmed parallel curve with a loop apart from its ends".into(),
            ));
        }
        return Ok(vec![chain]);
    }
    while let Some(first) = left.pop() {
        let mut lp = vec![first];
        loop {
            let at = end(*lp.last().expect("a piece"));
            if close(at, start(lp[0])) {
                break;
            }
            let Some(next) = left.iter().position(|&r| close(start(r), at)) else {
                return Err(Error::Unsupported(
                    "a trimmed parallel curve whose pieces do not close".into(),
                ));
            };
            lp.push(left.swap_remove(next));
        }
        chains.push(lp);
    }
    Ok(chains)
}

/// The crossing of each swallowtail: for each run between two cusps where the parallel runs
/// backwards, the parameters `a` before it and `b` after it where `q(a) = q(b)`, by Newton's method
/// from where the polylines of the two runs either side cross, those taken over a window three
/// times the run's length each side (a swallowtail's crossing lies about √3 times as far from the
/// middle of its cusps as they do, where the curvature peaks smoothly) and widened until they
/// cross.
fn swallowtails(curve: &Stretch, side: f64, d: f64, cusps: &[f64]) -> Vec<(f64, f64)> {
    let span = curve.span();
    let g = |u: f64| d * curve.bend(u, side) - 1.0;
    let mut out = Vec::new();
    let n = cusps.len();
    for i in 0..n {
        let c1 = cusps[i];
        let c2 = if i + 1 < n {
            cusps[i + 1]
        } else if curve.closed {
            cusps[0] + span
        } else {
            break;
        };
        if c2 <= c1 || g(0.5 * (c1 + c2)) <= 0.0 {
            continue;
        }
        let w = c2 - c1;
        let mut window = 3.0 * w;
        let found = loop {
            let (lo, hi) = if curve.closed {
                (c1 - window, c2 + window)
            } else {
                ((c1 - window).max(curve.start), (c2 + window).min(curve.end))
            };
            let line = |a: f64, b: f64| -> Vec<(f64, Vec2)> {
                (0..=64)
                    .map(|k| {
                        let u = a + (b - a) * k as f64 / 64.0;
                        (u, curve.parallel(u, side, d).0)
                    })
                    .collect()
            };
            let (left, right) = (line(lo, c1), line(c2, hi));
            let mut hit = None;
            'search: for p in left.windows(2) {
                for q in right.windows(2) {
                    if let Some((s, t)) = segments_cross(p[0].1, p[1].1, q[0].1, q[1].1) {
                        let a = p[0].0 + (p[1].0 - p[0].0) * s;
                        let b = q[0].0 + (q[1].0 - q[0].0) * t;
                        if let Ok(Some((a, b))) = refined(curve, side, d, a, b)
                            && a < c1
                            && b > c2
                        {
                            hit = Some((a, b));
                            break 'search;
                        }
                    }
                }
            }
            if hit.is_some() || hi - lo >= 2.0 * span {
                break hit;
            }
            if !curve.closed && lo <= curve.start && hi >= curve.end {
                break None;
            }
            window *= 2.0;
        };
        if let Some(ab) = found {
            out.push(ab);
        }
    }
    out
}

/// Where the parallel crosses itself between parts far apart along the curve: where its polyline
/// through samples (and the cusps, so each run between them is a polyline of its own) crosses
/// itself, refined by Newton's method.
fn far_crossings(curve: &Stretch, side: f64, d: f64, cusps: &[f64]) -> Result<Vec<(f64, f64)>> {
    let us = curve.samples(SAMPLES, cusps);
    let pts: Vec<Vec2> = us.iter().map(|&u| curve.parallel(u, side, d).0).collect();
    let mut out = Vec::new();
    for (i, j, a, b) in crossings(&pts, curve.closed) {
        let next = |k: usize| {
            if k + 1 < us.len() {
                us[k + 1]
            } else {
                us[0] + curve.span()
            }
        };
        let ua = us[i] + (next(i) - us[i]) * a;
        let ub = us[j] + (next(j) - us[j]) * b;
        // Steps that close on one point of the parallel started beside a cusp, where its
        // polyline crossed only itself; a swallowtail's crossing is found apart.
        if let Some(ab) = refined(curve, side, d, ua, ub)? {
            out.push(ab);
        }
    }
    Ok(out)
}

/// `x` folded into the circle of length `period`: how far it is from a whole number of periods.
fn circular(x: f64, period: f64) -> f64 {
    let r = x.rem_euclid(period);
    r.min(period - r)
}

/// Where segments `p0 p1` and `q0 q1` cross, as the fraction along each.
fn segments_cross(p0: Vec2, p1: Vec2, q0: Vec2, q1: Vec2) -> Option<(f64, f64)> {
    let (dp, dq) = (p1 - p0, q1 - q0);
    let den = dp.cross(dq);
    if den == 0.0 {
        return None;
    }
    let a = (q0 - p0).cross(dq) / den;
    let b = (q0 - p0).cross(dp) / den;
    ((0.0..1.0).contains(&a) && (0.0..1.0).contains(&b)).then_some((a, b))
}

/// Where the polyline through `pts`, closed where `closed`, crosses itself: the two segments'
/// indices and the fraction along each, segments that share an end left out.
fn crossings(pts: &[Vec2], closed: bool) -> Vec<(usize, usize, f64, f64)> {
    let n = pts.len();
    let count = if closed { n } else { n - 1 };
    let seg = |i: usize| (pts[i], pts[(i + 1) % n]);
    let mut order: Vec<usize> = (0..count).collect();
    let lo = |i: usize| seg(i).0.x.min(seg(i).1.x);
    let hi = |i: usize| seg(i).0.x.max(seg(i).1.x);
    order.sort_by(|&a, &b| lo(a).total_cmp(&lo(b)));
    let mut out = Vec::new();
    let mut active: Vec<usize> = Vec::new();
    for &i in &order {
        active.retain(|&j| hi(j) >= lo(i));
        let (p, q) = seg(i);
        for &j in &active {
            if (i + 1) % n == j || (j + 1) % n == i {
                continue;
            }
            let (r, s) = seg(j);
            if let Some((a, b)) = segments_cross(p, q, r, s) {
                let (i, j, a, b) = if i < j { (i, j, a, b) } else { (j, i, b, a) };
                out.push((i, j, a, b));
            }
        }
        active.push(i);
    }
    out
}

/// The crossing of the parallel with itself near parameters `a` and `b`, by Newton steps on
/// `q(a) − q(b) = 0`; `None` where they close on one point of the parallel (`a = b`), which is no
/// crossing, and an error where they do not close.
fn refined(
    curve: &Stretch,
    side: f64,
    d: f64,
    mut a: f64,
    mut b: f64,
) -> Result<Option<(f64, f64)>> {
    let fail = || {
        Err(Error::Unsupported(
            "a parallel curve whose crossing with itself is not found".into(),
        ))
    };
    let mut converged = false;
    for _ in 0..60 {
        let (pa, da) = curve.parallel(a, side, d);
        let (pb, db) = curve.parallel(b, side, d);
        let f = pa - pb;
        if f.norm() <= 1e-14 * (1.0 + d) {
            converged = true;
            break;
        }
        // da·Δa − db·Δb = −f, by Cramer's rule.
        let det = db.cross(da);
        if det.abs() <= 1e-300 {
            break;
        }
        a += f.cross(db) / det;
        b += f.cross(da) / det;
        if !(a.is_finite() && b.is_finite()) {
            return fail();
        }
    }
    if !converged {
        let (pa, _) = curve.parallel(a, side, d);
        let (pb, _) = curve.parallel(b, side, d);
        if pa.dist(pb) > 1e-9 * (1.0 + d) {
            return fail();
        }
    }
    if curve.apart(a, b) <= 1e-9 * curve.span() {
        return Ok(None);
    }
    // Off an open curve's ends the parallel is not the stretch's: no crossing of it.
    let outside = |u: f64| u < curve.start || u > curve.end;
    if !curve.closed && (outside(a) || outside(b)) {
        return Ok(None);
    }
    Ok(Some(if curve.closed || a < b {
        (a, b)
    } else {
        (b, a)
    }))
}
