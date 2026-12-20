//! The fins of a face's sweep cut off where its sheet folds back over itself (see [`super::tails`]).
//! Past a cusp edge the sheet runs back inside what the body sweeps, and what bounds the sweep
//! there is found from the cusp edge's ends where the span starts or ends. From each such end the
//! sheet's crossing with the body at that end of the span runs off; the stretch of it on the part
//! of the body's face the sweep keeps there cuts both the sheet and that part. It runs either to
//! another cusp edge's end, or to the place where the face's grazing curve there meets the sheet
//! again: from there the sheet's double curve runs back to a swallowtail point. Everything here is
//! read from the sheet's exact equations; each curve is cut where it crosses a seam of the plane or
//! of the body's face, and each stretch between is one piece of the result.

use super::Ctx;
use super::charmap::CharMap;
use super::tails::{self, Sheet, Step, System};
use crate::boolean::domain::Where;
use crate::{
    Error, Result,
    geom::{Curve, Surface},
    math::{Point3, Transform, Vec2},
};

/// A stretch of a new curve: its curve, its ends (points of the plan), its places along the face's
/// plane (one for a crossing with the body, two for a double curve, in the order of its
/// parameter), and its place on the body's face at an end of the span (0 the start, 1 the end).
pub(super) struct Stretch {
    pub curve: Curve,
    pub range: (f64, f64),
    pub ends: (usize, usize),
    pub images: Vec<Vec<Vec2>>,
    pub cap: Option<(usize, Vec<Vec2>)>,
    /// Whether it divides what the sweep keeps rather than bounding it: the line that parts a
    /// face's two sides of a double curve where they meet at its swallowtail point.
    pub divide: bool,
}

/// What a point of the plan cuts: the face's grazing curve where the span starts (0) or ends (1),
/// a grazing curve along an edge that bounds the face's plane, or an edge of the body's face at an
/// end of the span.
#[derive(Clone, Copy, Debug)]
pub(super) enum Host {
    EndCurve(usize),
    Graze,
    CapEdge(usize),
    /// The dividing line through swallowtail point `k` (see [`Lines`]): a new curve, not a piece
    /// already made, so nothing is split.
    Divide(usize),
}

/// The two lines of the plane through each swallowtail point a double curve runs to, one of
/// constant `x` and one of constant `τ`, and the places along each, as the other coordinate and a
/// point of the plan, where the plan's curves cross it or end on it. Near such a point the face
/// kept runs on both sides of the double curve, which meet there along the sheet's kernel, and
/// the sheet's rank drops there. A reader that finds an edge's place on its face by Newton's
/// method from its last cannot tell the two sides apart on one surface, and its steps by the point
/// run off along the kernel. The lines part what is kept wherever they cross it, so each face
/// beside the point lies in one quarter about it, on a surface of its own with the point at a
/// corner, which holds no place of the other side and where a step that runs off is held at the
/// point. Line `k` of `n` points is of constant `x` through point `k`, line `n + k` of constant
/// `τ`.
struct Lines {
    tails: Vec<Vec2>,
    at: Vec<Vec<(f64, usize)>>,
    reached: Vec<bool>,
}

impl Lines {
    /// Whether line `k` is one of constant `x`, and its constant.
    fn line(&self, k: usize) -> (bool, f64) {
        let n = self.tails.len();
        if k < n {
            (true, self.tails[k].y)
        } else {
            (false, self.tails[k - n].x)
        }
    }

    /// The coordinate along line `k` of its place `q`.
    fn along(&self, k: usize, q: Vec2, wrap: &dyn Fn(f64) -> f64) -> f64 {
        if self.line(k).0 { q.x } else { wrap(q.y) }
    }

    /// Whether `q` lies on line `k`.
    fn holds(&self, k: usize, q: Vec2, period: Option<f64>, len: Vec2) -> bool {
        match self.line(k) {
            (true, x) => {
                let per = period.unwrap_or(OPEN);
                let r = (q.y - x).rem_euclid(per);
                r.min(per - r) <= 1e-9 * len.y
            }
            (false, t) => (q.x - t).abs() <= 1e-9 * len.x,
        }
    }
}

/// Where a piece already made is cut: at point `point` of the plan, at `at` in the face's plane.
pub(super) struct Split {
    pub host: Host,
    pub point: usize,
    pub at: Option<Vec2>,
}

/// How a face's sweep is cut where it folds.
pub(super) struct Plan {
    pub points: Vec<Point3>,
    pub stretches: Vec<Stretch>,
    pub splits: Vec<Split>,
    /// Places of the plane on its cusp edges: a region holding one lies inside the sweep.
    pub folds: Vec<Vec2>,
    /// The crossings with the body's face at an end that run across the span to the other end:
    /// their far ends (points of the plan), their places there on the face, and the ends they
    /// start at ([`close_ends`]).
    pub pasts: Vec<(usize, Vec2, usize)>,
}

fn unsupported<T>(what: &str) -> Result<T> {
    Err(Error::Unsupported(format!(
        "a sweep along a motion whose velocity changes on the body, whose swept face folds {what}"
    )))
}

/// A curve followed through its unknowns, and the equations it solves.
struct Traced<'f, const N: usize> {
    f: &'f System<'f, N>,
    pts: Vec<[f64; N]>,
    /// Whether its last point is one where its equations are singular, a swallowtail point where
    /// the double curve meets the cusp edge's own solutions at `ε = 0`. Its unknowns are smooth
    /// functions of `ε` there (in the swallowtail's normal form `m` moves as `ε²` and the
    /// direction as `ε`), and its last segment is read by interpolation in `ε` through its last
    /// four points, good to `ε⁴`, where Newton steps lose their footing.
    straight: bool,
}

impl<const N: usize> Traced<'_, N> {
    /// The point a fraction `s` of the way from point `k` to the next, settled onto the curve.
    fn at(&self, k: usize, s: f64) -> Option<[f64; N]> {
        let (a, b) = (self.pts[k], self.pts[k + 1]);
        if s <= 0.0 {
            return Some(a);
        }
        if s >= 1.0 {
            return Some(b);
        }
        if self.straight && k + 2 == self.pts.len() {
            let n = self.pts.len();
            if n < 4 {
                return None;
            }
            let nodes = &self.pts[n - 4..];
            let e = a[N - 1] + (b[N - 1] - a[N - 1]) * s;
            let weight = |j: usize| {
                (0..4)
                    .filter(|&i| i != j)
                    .map(|i| (e - nodes[i][N - 1]) / (nodes[j][N - 1] - nodes[i][N - 1]))
                    .product::<f64>()
            };
            let w: Vec<f64> = (0..4).map(weight).collect();
            return Some(std::array::from_fn(|i| {
                if i == N - 1 {
                    e
                } else {
                    (0..4).map(|j| w[j] * nodes[j][i]).sum()
                }
            }));
        }
        let guess: [f64; N] = std::array::from_fn(|i| a[i] + (b[i] - a[i]) * s);
        let dir: [f64; N] = std::array::from_fn(|i| b[i] - a[i]);
        tails::settle(self.f, guess, &dir)
    }

    /// Where `h` reaches `target` between point `k` and the next, by bisection along the curve.
    fn root(&self, k: usize, h: &dyn Fn(&[f64; N]) -> f64, target: f64) -> Option<[f64; N]> {
        let (mut lo, mut hi) = (0.0, 1.0);
        let below = h(&self.pts[k]) < target;
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            let p = self.at(k, mid)?;
            if (h(&p) < target) == below {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        self.at(k, 0.5 * (lo + hi))
    }
}

/// `x` moved by whole periods to lie nearest `near`.
fn near_turn(x: f64, near: f64, period: f64) -> f64 {
    x + ((near - x) / period).round() * period
}

/// The places a stretch is cut along a traced curve: point `k` the segment, and the point.
type Cuts<const N: usize> = Vec<(usize, [f64; N], Host)>;

/// A period longer than any curve of a plane that does not close round: crossings of a single
/// value are found as of a period's.
const OPEN: f64 = 1e300;

/// The values `h` steps across `lo + j·period` at between the curve's points, unwrapped along it.
fn crossings<const N: usize>(
    tr: &Traced<N>,
    h: &dyn Fn(&[f64; N]) -> f64,
    lo: f64,
    period: f64,
    host: Host,
    out: &mut Cuts<N>,
) -> Result<()> {
    let mut prev = h(&tr.pts[0]);
    for k in 0..tr.pts.len() - 1 {
        let next = near_turn(h(&tr.pts[k + 1]), prev, period);
        let (ja, jb) = (
            ((prev - lo) / period).floor(),
            ((next - lo) / period).floor(),
        );
        if ja != jb {
            if (ja - jb).abs() > 1.0 {
                return unsupported("across a seam twice in one step");
            }
            let target = lo + ja.max(jb) * period;
            // Unwrapped along the segment near its start's value.
            let start = prev;
            let g = move |y: &[f64; N]| near_turn(h(y), start, period);
            let Some(p) = tr.root(k, &g, target) else {
                return unsupported("where its curves cross a seam that cannot be found");
            };
            out.push((k, p, host));
        }
        prev = next;
    }
    Ok(())
}

/// The places a traced curve crosses the face's seam along the parameter the plane does not hold
/// (see [`CharMap::seam`]), `h` its place in the plane: where the face meets itself, and so where
/// the grazing curve along that seam is cut.
fn seam_crossings<const N: usize>(
    tr: &Traced<N>,
    h: &dyn Fn(&[f64; N]) -> Vec2,
    map: &CharMap,
    out: &mut Cuts<N>,
) -> Result<()> {
    let Some((i, lo, period)) = map.seam() else {
        return Ok(());
    };
    let failed = std::cell::Cell::new(false);
    let at = |y: &[f64; N]| {
        let q = h(y);
        match map.uv(q.x, q.y) {
            Some(uv) => [uv.x, uv.y][i],
            None => {
                failed.set(true);
                lo
            }
        }
    };
    crossings(tr, &at, lo, period, Host::Graze, out)?;
    if failed.get() {
        return unsupported("along a curve that leaves the face's map");
    }
    Ok(())
}

/// Whether `q` of the plane lies on the face's seam along the parameter the plane does not hold.
fn on_seam(map: &CharMap, q: Vec2) -> bool {
    let Some((i, lo, period)) = map.seam() else {
        return false;
    };
    map.uv(q.x, q.y).is_some_and(|uv| {
        let r = ([uv.x, uv.y][i] - lo).rem_euclid(period);
        r.min(period - r) <= 1e-9 * period
    })
}

/// The places a traced curve crosses the dividing lines, `h` its place in the plane; not its own
/// ends, as where a double curve ends at the swallowtail point the lines run through.
fn divide_crossings<const N: usize>(
    tr: &Traced<N>,
    h: &dyn Fn(&[f64; N]) -> Vec2,
    lines: &Lines,
    period: Option<f64>,
    out: &mut Cuts<N>,
) -> Result<()> {
    let n = tr.pts.len();
    for k in 0..2 * lines.tails.len() {
        let mut cuts = Vec::new();
        match lines.line(k) {
            (true, x) => {
                let hx = |y: &[f64; N]| h(y).y;
                crossings(
                    tr,
                    &hx,
                    x,
                    period.unwrap_or(OPEN),
                    Host::Divide(k),
                    &mut cuts,
                )?;
            }
            (false, t) => {
                let ht = |y: &[f64; N]| h(y).x;
                crossings(tr, &ht, t, OPEN, Host::Divide(k), &mut cuts)?;
            }
        }
        let off = |c: &(usize, [f64; N], Host), q: &[f64; N]| {
            (0..N).map(|i| (c.1[i] - q[i]).powi(2)).sum::<f64>().sqrt() > 1e-9
        };
        out.extend(
            cuts.into_iter()
                .filter(|c| off(c, &tr.pts[0]) && off(c, &tr.pts[n - 1])),
        );
    }
    Ok(())
}

/// The stretches of a traced curve between its ends and the cuts along it: each its points along
/// the curve, the first and last exact. `cuts` is left in order along the curve, the order of the
/// stretches' ends, so that the `k`th cut ends the `k`th stretch.
fn stretches<const N: usize>(tr: &Traced<N>, cuts: &mut Cuts<N>) -> Vec<Vec<[f64; N]>> {
    // In order along the curve: by segment, then by distance from the segment's start.
    let d = |a: &[f64; N], b: &[f64; N]| (0..N).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>();
    cuts.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then(d(&a.1, &tr.pts[a.0]).total_cmp(&d(&b.1, &tr.pts[b.0])))
    });
    let mut out = Vec::new();
    let mut cur = vec![tr.pts[0]];
    let mut c = 0;
    for k in 0..tr.pts.len() - 1 {
        while c < cuts.len() && cuts[c].0 == k {
            cur.push(cuts[c].1);
            out.push(std::mem::replace(&mut cur, vec![cuts[c].1]));
            c += 1;
        }
        cur.push(tr.pts[k + 1]);
    }
    out.push(cur);
    out
}

/// The curve through a stretch's points `pts` of `tr`'s unknowns, each placed by `world`.
fn fit_stretch<const N: usize>(
    f: &System<N>,
    pts: &[[f64; N]],
    world: &dyn Fn(&[f64; N]) -> Option<Point3>,
    size: f64,
    straight: bool,
) -> Result<(Curve, (f64, f64))> {
    let tr = Traced {
        f,
        pts: pts.to_vec(),
        straight,
    };
    let mut lens = vec![0.0];
    for w in pts.windows(2) {
        let l = (0..N)
            .map(|i| (w[1][i] - w[0][i]).powi(2))
            .sum::<f64>()
            .sqrt();
        lens.push(lens.last().copied().unwrap_or(0.0) + l);
    }
    let total = *lens.last().expect("a stretch has points");
    let ends = (
        world(&pts[0]).ok_or_else(|| Error::Numerical("a fold's curve has no point".into()))?,
        world(&pts[pts.len() - 1])
            .ok_or_else(|| Error::Numerical("a fold's curve has no point".into()))?,
    );
    let failed = std::cell::Cell::new(false);
    let at = |s: f64| -> Point3 {
        let x = s * total;
        let k = lens.partition_point(|&l| l <= x).clamp(1, pts.len() - 1) - 1;
        let f = ((x - lens[k]) / (lens[k + 1] - lens[k]).max(1e-300)).clamp(0.0, 1.0);
        match tr.at(k, f).and_then(|y| world(&y)) {
            Some(p) => p,
            None => {
                failed.set(true);
                ends.0
            }
        }
    };
    let fitted = super::super::grazing::fit_exact(&at, (0.0, 1.0), ends, size);
    let fitted = fitted?;
    if failed.get() {
        return Err(Error::Numerical(
            "a fold's curve could not be followed between its points".into(),
        ));
    }
    Ok(fitted)
}

/// A cusp edge's end on an end line of the plane.
struct Root {
    end: usize,
    x: f64,
}

/// How a crossing with the body runs from a cusp edge's end.
enum Leg {
    /// Back to another cusp edge's end, on the same end line.
    Direct(usize),
    /// To the place the face's grazing curve there meets the sheet again.
    Meets,
    /// Across the other end line, where the grazing curve there passes through the body's face
    /// at this end.
    Past,
}

/// How far into the span, as a part of it, a crossing or a cusp edge must run before it is read
/// as leaving its end line: one that comes back over that line without running deeper lies along
/// the sheet's line there, the grazing curve itself, within the reading of its places.
pub(super) const ALONG: f64 = 1e-3;

/// The plan of the cuts of the sheet `map` sweeps, the grazing curve of face `f`; `None` where it
/// does not fold, or where its jets do not hold.
pub(super) fn plan(ctx: &Ctx, map: &CharMap, f: usize) -> Result<Option<Plan>> {
    let sheet = Sheet::new(map);
    let (span, lo, len) = (ctx.span, sheet.lo, sheet.len);
    if sheet.d1(lo + len * 0.5).is_none() {
        return Ok(None);
    }
    let period = map.period();
    let surface = map.surface_of();
    let dom = &ctx.faces[f].dom;
    let size = ctx.size;
    // The plane's `x` moved by whole periods into its range.
    let wrap = |x: f64| match period {
        Some(p) => lo.y + (x - lo.y).rem_euclid(p),
        None => x,
    };
    let mut roots: Vec<Root> = Vec::new();
    for end in 0..2 {
        let tau = if end == 0 { span.0 } else { span.1 };
        for x in sheet.roots_along(tau, 2048) {
            let x = wrap(x);
            let same = |r: &Root| {
                r.end == end
                    && match period {
                        Some(p) => near_turn(r.x, x, p) == r.x && (r.x - x).abs() <= 1e-9 * p,
                        None => (r.x - x).abs() <= 1e-9 * len.y,
                    }
            };
            if !roots.iter().any(same) {
                roots.push(Root { end, x });
            }
        }
    }
    if roots.is_empty() {
        return Ok(None);
    }
    let h = 2e-3;
    let limit = 50_000;
    // The cusp edges, from their ends: where each runs, and the swallowtail points on them.
    let edge = tails::edge(&sheet);
    // An end on an end line off the face, where the plane runs past the face's sides, is no part
    // of the face's sweep, nor is its cusp edge where that never comes onto the face: dropped. One
    // that does would come onto the face across a side of it, which the plan does not follow.
    let on_face = |q: Vec2| {
        map.uv(q.x, q.y)
            .is_some_and(|uv| !matches!(dom.locate(surface.eval(uv.x, uv.y)), Where::Outside))
    };
    let mut kept = Vec::with_capacity(roots.len());
    for r in roots {
        let tau = if r.end == 0 { span.0 } else { span.1 };
        if on_face(Vec2::new(tau, r.x)) {
            kept.push(r);
            continue;
        }
        let z0 = sheet.scaled(Vec2::new(tau, r.x));
        let into = if r.end == 0 { [1.0, 0.0] } else { [-1.0, 0.0] };
        let pts = tails::follow(&edge, z0, into, h, limit, &mut |z| {
            if z[0] < 0.0 || z[0] > 1.0 {
                Step::Stop
            } else {
                Step::On
            }
        });
        let Some(pts) = pts else {
            return unsupported("along a cusp edge that cannot be followed across the span");
        };
        if pts.iter().any(|z| on_face(sheet.at(*z))) {
            return unsupported("along a cusp edge that comes onto the face across a side of it");
        }
    }
    let roots = kept;
    if roots.is_empty() {
        return Ok(None);
    }
    let mut folds = Vec::new();
    let mut chains: Vec<Vec<Vec2>> = Vec::new();
    let mut tails_at: Vec<Vec2> = Vec::new();
    for r in &roots {
        let z0 = sheet.scaled(Vec2::new(if r.end == 0 { span.0 } else { span.1 }, r.x));
        let into = if r.end == 0 { [1.0, 0.0] } else { [-1.0, 0.0] };
        let pts = tails::follow(&edge, z0, into, h, limit, &mut |z| {
            if z[0] < 0.0 || z[0] > 1.0 {
                Step::Stop
            } else {
                Step::On
            }
        });
        let Some(pts) = pts else {
            return unsupported("along a cusp edge that cannot be followed across the span");
        };
        if pts
            .iter()
            .any(|z| (0.0..=1.0).contains(&z[0]) && !on_face(sheet.at(*z)))
        {
            return unsupported("along a cusp edge that leaves the face across a side of it");
        }
        // The last place along the edge where the rate along the kernel is clear of how far its
        // reading may stand off, its sign, and whether places not clear have come since. A
        // swallowtail lies between two clear places of opposite sign; clear places of one sign
        // with places not clear between them may hold two or none, and the edge is refused; an
        // edge clear nowhere has a rate that vanishes along it, which is no sign change.
        let mut prev: Option<(f64, Vec2, bool)> = None;
        let mut clear = 0usize;
        chains.push(pts.iter().map(|z| sheet.at(*z)).collect());
        // A cusp edge that comes back over its end line within [`ALONG`] holds no place off it.
        let inward = |z: &[f64; 2]| if r.end == 0 { z[0] } else { 1.0 - z[0] };
        let along =
            pts.last().is_some_and(|z| inward(z) < 0.0) && pts.iter().all(|z| inward(z) <= ALONG);
        for z in &pts[..pts.len() - 1] {
            let q = sheet.at(*z);
            if !along {
                folds.push(Vec2::new(q.x, wrap(q.y)));
            }
            let Some((k, off)) = sheet.tail_read(q) else {
                continue;
            };
            if k.abs() <= off {
                if let Some(p) = prev.as_mut() {
                    p.2 = true;
                }
                continue;
            }
            clear += 1;
            if let Some((pk, pq, gap)) = prev {
                if (pk > 0.0) != (k > 0.0) {
                    let Some(s) = tails::swallowtail(&sheet, pq.lerp(q, 0.5)) else {
                        return unsupported("at a swallowtail point that cannot be found");
                    };
                    let s = Vec2::new(s.x, wrap(s.y));
                    if !tails_at.iter().any(|t| t.dist(s) <= 1e-9 * len.norm()) {
                        tails_at.push(s);
                    }
                } else if gap {
                    return unsupported(
                        "along a cusp edge whose rate along its kernel cannot be told from its rounding",
                    );
                }
            }
            prev = Some((k, q, false));
        }
        if clear == 0 && pts.len() > 2 && !along {
            return unsupported("along a cusp edge whose rate along its kernel vanishes along it");
        }
    }
    let mut plan = Plan {
        points: Vec::new(),
        stretches: Vec::new(),
        splits: Vec::new(),
        folds,
        pasts: Vec::new(),
    };
    let mut lines = Lines {
        tails: tails_at.clone(),
        at: vec![Vec::new(); 2 * tails_at.len()],
        reached: vec![false; tails_at.len()],
    };
    // Each cusp edge's end on an end line is a vertex where its crossing is kept.
    let mut root_point: Vec<Option<usize>> = vec![None; roots.len()];
    let mut point_of = |plan: &mut Plan, k: usize| -> Result<usize> {
        if let Some(p) = root_point[k] {
            return Ok(p);
        }
        let r = &roots[k];
        let at = Vec2::new(if r.end == 0 { span.0 } else { span.1 }, r.x);
        let Some((p, _, _)) = sheet.d1(at) else {
            return unsupported("where a cusp edge's end has no point");
        };
        plan.points.push(p);
        let id = plan.points.len() - 1;
        plan.splits.push(Split {
            host: Host::EndCurve(r.end),
            point: id,
            at: Some(at),
        });
        root_point[k] = Some(id);
        Ok(id)
    };
    let mut done: Vec<(usize, usize)> = Vec::new();
    for (k, r) in roots.iter().enumerate() {
        let tau = if r.end == 0 { span.0 } else { span.1 };
        let end_z = r.end as f64;
        let pose = ctx.pose(tau);
        let back = pose.inverse();
        let cross = tails::cap_crossing(&sheet, pose, end_z);
        let tw = ctx.twist(tau);
        let out = ctx.faces[f].out;
        // The rate at the body's point the sheet's point is at, on the face where the span ends.
        let cap_rate = |z: &[f64; 2]| -> Option<f64> {
            let p = sheet.d1(sheet.at(*z))?.0;
            let uv = surface.project(back.point(p));
            Some(
                surface
                    .normal(uv.x, uv.y)
                    .dot(tw.at(surface.eval(uv.x, uv.y)))
                    * out,
            )
        };
        let inward = |z: &[f64; 2]| if r.end == 0 { z[0] } else { 1.0 - z[0] };
        let z0 = sheet.scaled(Vec2::new(tau, r.x));
        let into = if r.end == 0 { [1.0, 0.0] } else { [-1.0, 0.0] };
        // The crossing followed from `z0` along `into`, the face's rate keeping the sign `sign`
        // once it is set: its points, that sign, and whether it stopped where the rate changes
        // sign (meeting the grazing curve) or past the span's other end.
        let run = |z0: [f64; 2], into: [f64; 2], mut sign: Option<f64>| {
            let (mut met, mut past, mut back, mut off) = (false, false, false, false);
            let mut n = 0usize;
            let pts = tails::follow(&cross, z0, into, h, limit, &mut |z| {
                n += 1;
                if inward(z) < 0.0 {
                    back = true;
                    return Step::Stop;
                }
                // Off the face between the end lines: across a side of it.
                if inward(z) > ALONG && inward(z) < 1.0 && !on_face(sheet.at(*z)) {
                    off = true;
                    return Step::Stop;
                }
                // Past the span's other end, where the grazing curve there lies on the face, the
                // sheet is no part of the sweep.
                if inward(z) > 1.0 {
                    let q = sheet.at(*z);
                    let on_face = map.uv(q.x, q.y).is_some_and(|uv| {
                        !matches!(dom.locate(surface.eval(uv.x, uv.y)), Where::Outside)
                    });
                    if on_face {
                        past = true;
                        return Step::Stop;
                    }
                }
                let Some(g) = cap_rate(z) else {
                    return Step::Stop;
                };
                match sign {
                    None if inward(z) > ALONG => {
                        sign = Some(g.signum());
                        Step::On
                    }
                    Some(s) if n > 2 && g.signum() != s => {
                        met = true;
                        Step::Stop
                    }
                    _ => Step::On,
                }
            });
            (pts, sign, met, past, back, off)
        };
        let (pts, sign, mut met, mut past, returned, off) = run(z0, into, None);
        if off {
            return unsupported(
                "where its crossing with the body leaves the face across a side of it",
            );
        }
        // Back over the end line within [`ALONG`]: the crossing cuts nothing.
        if pts.is_some() && sign.is_none() && returned {
            continue;
        }
        let (Some(mut pts), Some(mut sign)) = (pts, sign) else {
            return unsupported("where its crossing with the body cannot be followed");
        };
        // The part of the body's face the sweep keeps: carried outward where the span ends,
        // inward where it starts. A crossing that starts on the other part and meets the grazing
        // curve goes on over the part kept from there, where the sheet passes through that
        // curve: it is kept from that place, which starts a double curve as one that ends there
        // does.
        let mut start: Option<(Traced<2>, usize)> = None;
        if (sign > 0.0) != (r.end == 1) {
            if !met {
                continue;
            }
            let first = Traced {
                f: &cross,
                pts,
                straight: false,
            };
            let n = first.pts.len();
            let g = |z: &[f64; 2]| cap_rate(z).unwrap_or(0.0) * sign;
            let Some(q) = first.root(n - 2, &g, 0.0) else {
                return unsupported("where its crossing meets the grazing curve at no place found");
            };
            let mut back_pts = first.pts;
            back_pts[n - 1] = q;
            let first = Traced {
                f: &cross,
                pts: back_pts,
                straight: false,
            };
            let Some((p, _, _)) = sheet.d1(sheet.at(q)) else {
                return unsupported("where a crossing has no point");
            };
            plan.points.push(p);
            let q_id = plan.points.len() - 1;
            let prev = first.pts[n - 2];
            let d = [q[0] - prev[0], q[1] - prev[1]];
            let l = d[0].hypot(d[1]);
            if l <= 0.0 {
                return unsupported("where its crossing meets the grazing curve at no place found");
            }
            sign = -sign;
            let again;
            let off;
            (again, _, met, past, _, off) = run(q, [d[0] / l, d[1] / l], Some(sign));
            if off {
                return unsupported(
                    "where its crossing with the body leaves the face across a side of it",
                );
            }
            let Some(again) = again else {
                return unsupported("where its crossing with the body cannot be followed");
            };
            // Back to an end line or the grazing curve it runs as another crossing does, from
            // the far side: that one is followed from its own start.
            if !past {
                plan.points.pop();
                continue;
            }
            pts = again;
            pts[0] = q;
            start = Some((first, q_id));
        }
        let leg = if past {
            Leg::Past
        } else if met {
            Leg::Meets
        } else {
            // Back on the end line, at another cusp edge's end.
            pts.pop();
            let last = sheet.at(*pts.last().expect("a crossing has points"));
            let other = roots
                .iter()
                .enumerate()
                .filter(|(j, o)| *j != k && o.end == r.end)
                .min_by(|a, b| {
                    let d = |o: &Root| match period {
                        Some(p) => (near_turn(o.x, last.y, p) - last.y).abs(),
                        None => (o.x - last.y).abs(),
                    };
                    d(a.1).total_cmp(&d(b.1))
                });
            let Some((j, o)) = other else {
                return unsupported("where a crossing with the body ends at no cusp edge");
            };
            let ox = match period {
                Some(p) => near_turn(o.x, last.y, p),
                None => o.x,
            };
            if (ox - last.y).abs() > 1e-2 * len.y {
                return unsupported("where a crossing with the body ends off a cusp edge");
            }
            pts.push(sheet.scaled(Vec2::new(tau, ox)));
            Leg::Direct(j)
        };
        let traced = Traced {
            f: &cross,
            pts,
            straight: false,
        };
        // The crossing's last place, refined onto the grazing curve.
        let traced = if let Leg::Meets = leg {
            let n = traced.pts.len();
            let g = |z: &[f64; 2]| cap_rate(z).unwrap_or(0.0) * sign;
            let Some(x) = traced.root(n - 2, &g, 0.0) else {
                return unsupported("where its crossing meets the grazing curve at no place found");
            };
            let mut pts = traced.pts;
            pts[n - 1] = x;
            Traced {
                f: &cross,
                pts,
                straight: false,
            }
        } else if let Leg::Past = leg {
            // Its last place, refined onto the other end line.
            let n = traced.pts.len();
            let Some(x) = traced.root(n - 2, &inward, 1.0) else {
                return unsupported("where its crossing leaves the span at no place found");
            };
            let mut pts = traced.pts;
            pts[n - 1] = x;
            Traced {
                f: &cross,
                pts,
                straight: false,
            }
        } else {
            traced
        };
        let a_id = match &start {
            Some((_, q_id)) => *q_id,
            None => point_of(&mut plan, k)?,
        };
        let b_id = match leg {
            Leg::Direct(j) => {
                let pair = (k.min(j), k.max(j));
                if done.contains(&pair) {
                    continue;
                }
                done.push(pair);
                point_of(&mut plan, j)?
            }
            Leg::Past => {
                let last = sheet.at(*traced.pts.last().expect("a crossing has points"));
                let Some((p, _, _)) = sheet.d1(last) else {
                    return unsupported("where a crossing has no point");
                };
                let Some(uv) = map.uv(last.x, last.y) else {
                    return unsupported("where a crossing leaves the span at no place on the face");
                };
                plan.points.push(p);
                let id = plan.points.len() - 1;
                plan.splits.push(Split {
                    host: Host::EndCurve(1 - r.end),
                    point: id,
                    at: Some(Vec2::new(last.x, wrap(last.y))),
                });
                plan.pasts.push((id, uv, r.end));
                id
            }
            Leg::Meets => {
                let last = sheet.at(*traced.pts.last().expect("a crossing has points"));
                let Some((p, _, _)) = sheet.d1(last) else {
                    return unsupported("where a crossing has no point");
                };
                plan.points.push(p);
                plan.points.len() - 1
            }
        };
        // The leg's place on the body's face, followed continuously.
        let cap_uv = |z: &[f64; 2], near: Option<Vec2>| -> Option<Vec2> {
            let p = sheet.d1(sheet.at(*z))?.0;
            let mut uv = surface.project(back.point(p));
            if let Some(n) = near {
                if let Some(pu) = surface.u_period() {
                    uv.x = near_turn(uv.x, n.x, pu);
                }
                if let Some(pv) = surface.v_period() {
                    uv.y = near_turn(uv.y, n.y, pv);
                }
            }
            Some(uv)
        };
        let mut cuts: Cuts<2> = Vec::new();
        let hx = |z: &[f64; 2]| sheet.at(*z).y;
        if let Some(p) = period {
            crossings(&traced, &hx, lo.y, p, Host::Graze, &mut cuts)?;
        }
        let hq = |z: &[f64; 2]| sheet.at(*z);
        seam_crossings(&traced, &hq, map, &mut cuts)?;
        divide_crossings(&traced, &hq, &lines, period, &mut cuts)?;
        // The body's face's seams, where its domain closes round.
        let full = |a: f64, b: f64, p: f64| (b - a - p).abs() <= 1e-9 * p;
        let seed = cap_uv(&traced.pts[0], None)
            .ok_or_else(|| Error::Numerical("a crossing has no place on the body".into()))?;
        let cu = |z: &[f64; 2]| cap_uv(z, Some(seed)).map_or(0.0, |uv| uv.x);
        let cv = |z: &[f64; 2]| cap_uv(z, Some(seed)).map_or(0.0, |uv| uv.y);
        if let Some(pu) = surface.u_period()
            && full(dom.lo.x, dom.hi.x, pu)
        {
            crossings(&traced, &cu, dom.lo.x, pu, Host::CapEdge(r.end), &mut cuts)?;
        }
        if let Some(pv) = surface.v_period()
            && full(dom.lo.y, dom.hi.y, pv)
        {
            crossings(&traced, &cv, dom.lo.y, pv, Host::CapEdge(r.end), &mut cuts)?;
        }
        let parts = stretches(&traced, &mut cuts);
        let hosts: Vec<(Host, Vec2)> = cuts.iter().map(|c| (c.2, sheet.at(c.1))).collect();
        let world = |z: &[f64; 2]| sheet.d1(sheet.at(*z)).map(|d| d.0);
        let mut from = a_id;
        for (i, part) in parts.iter().enumerate() {
            let to = if i + 1 == parts.len() {
                b_id
            } else {
                let (host, at) = hosts[i];
                plan.points.push(
                    world(&part[part.len() - 1])
                        .ok_or_else(|| Error::Numerical("a crossing's cut has no point".into()))?,
                );
                let id = plan.points.len() - 1;
                match host {
                    Host::Divide(k) => {
                        let along = lines.along(k, at, &wrap);
                        lines.at[k].push((along, id));
                    }
                    _ => plan.splits.push(Split {
                        host,
                        point: id,
                        at: matches!(host, Host::Graze).then(|| Vec2::new(at.x, wrap(at.y))),
                    }),
                }
                id
            };
            let (curve, range) = fit_stretch(&cross, part, &world, size, false)?;
            let plane: Vec<Vec2> = part.iter().map(|z| sheet.at(*z)).collect();
            let mut uvs: Vec<Vec2> = Vec::with_capacity(part.len());
            for z in part {
                let near = uvs.last().copied().or(Some(seed));
                uvs.push(cap_uv(z, near).ok_or_else(|| {
                    Error::Numerical("a crossing has no place on the body".into())
                })?);
            }
            plan.stretches.push(Stretch {
                curve,
                range,
                ends: (from, to),
                images: vec![shift_into(&plane, lo.y, period)],
                cap: Some((r.end, shift_uvs(&uvs, dom.lo, surface))),
                divide: false,
            });
            from = to;
        }
        if let Some((first, q_id)) = &start {
            double_from(
                ctx,
                &sheet,
                map,
                &mut plan,
                first,
                (*q_id, r.end, tau),
                &tails_at,
                &mut lines,
                period,
            )?;
        }
        if let Leg::Meets = leg {
            double_from(
                ctx,
                &sheet,
                map,
                &mut plan,
                &traced,
                (b_id, r.end, tau),
                &tails_at,
                &mut lines,
                period,
            )?;
        }
    }
    divide(ctx, &sheet, map, &mut plan, &mut lines, &chains, period)?;
    Ok(Some(plan))
}

/// The cuts across the body's face `f` at the span's ends that join its crossings run across the
/// span (`pasts`, from every plane of the face: each one's far end, its place there on the face,
/// and the end it starts at). Where one runs across, the grazing curve at the far end passes
/// through the body's face at the near end, and the two faces cross from there: two places `a`,
/// `b` of the face with one point, `pose_near·S(a) = pose_far·S(b)`. That curve runs within the
/// parts of both faces the sweep keeps until it leaves one across its grazing curve, where
/// another crossing that runs across ends: from the near end where it leaves the far face, from
/// the far end where it leaves the near face. Each curve cuts both faces. Where any crossing is
/// left unjoined no cut is made, and the crossings bound the sweep's faces alone, which do not
/// close.
pub(super) fn close_ends(ctx: &mut Ctx, f: usize, pasts: &[(usize, Vec2, usize)]) -> Result<()> {
    let cuts = ends_cross(ctx, f, pasts)?;
    for (curve, range, ends, caps) in cuts {
        ctx.pieces.push(super::sew::PieceGeom {
            curve: Some(std::rc::Rc::new(curve)),
            range,
            v0: ends.0,
            v1: ends.1,
            tol: crate::tol::LINEAR,
        });
        let piece = ctx.pieces.len() - 1;
        for (end, uvs) in caps {
            ctx.chords.push(Chord {
                end,
                face: f,
                piece,
                uvs,
            });
        }
    }
    Ok(())
}

/// A cut across the body's faces at both ends: its curve, range, ends' vertices, and its places
/// on the face at each end.
type EndsCut = (Curve, (f64, f64), (usize, usize), Vec<(usize, Vec<Vec2>)>);

/// The cuts [`close_ends`] makes, found before any is made.
fn ends_cross(ctx: &Ctx, f: usize, pasts: &[(usize, Vec2, usize)]) -> Result<Vec<EndsCut>> {
    let surface = &ctx.faces[f].surface;
    let dom = &ctx.faces[f].dom;
    let out = ctx.faces[f].out;
    let ext = (dom.hi - dom.lo).norm();
    let mut paired = vec![false; pasts.len()];
    let mut cuts = Vec::new();
    for i in 0..pasts.len() {
        if paired[i] {
            continue;
        }
        let (id, b, near) = pasts[i];
        let far = 1 - near;
        let tau = |e: usize| if e == 0 { ctx.span.0 } else { ctx.span.1 };
        let (pn, pf) = (ctx.pose(tau(near)), ctx.pose(tau(far)));
        let (tn, tf) = (ctx.twist(tau(near)), ctx.twist(tau(far)));
        // The rate the motion carries the face outward at, signed so the part kept is positive.
        let rate = |uv: Vec2, e: usize| {
            let tw = if e == near { &tn } else { &tf };
            let keep = if e == 1 { 1.0 } else { -1.0 };
            surface
                .normal(uv.x, uv.y)
                .dot(tw.at(surface.eval(uv.x, uv.y)))
                * out
                * keep
        };
        let both = |y: &[f64; 4]| -> tails::Values<4> {
            let (p, du, dv) = surface.d1(y[0], y[1]);
            let (q, eu, ev) = surface.d1(y[2], y[3]);
            let r = pn.point(p) - pf.point(q);
            let (du, dv) = (pn.vector(du), pn.vector(dv));
            let (eu, ev) = (pf.vector(eu), pf.vector(ev));
            let row = |k: usize| {
                let g = |v: crate::math::Vec3| [v.x, v.y, v.z][k];
                [g(du), g(dv), -g(eu), -g(ev)]
            };
            Some((vec![r.x, r.y, r.z], vec![row(0), row(1), row(2)]))
        };
        let x = ctx.pool[id];
        let a = surface.project(pn.inverse().point(x));
        let y0 = [a.x, a.y, b.x, b.y];
        let (r, _) = both(&y0).expect("the faces' equations hold");
        if r[0].hypot(r[1]).hypot(r[2]) > 1e-9 * ctx.size {
            return unsupported("where the body's faces at the span's ends do not meet");
        }
        let Some(t) = tails::tangent(&both, &y0, &[0.0, 0.0, 1.0, 0.0])
            .or_else(|| tails::tangent(&both, &y0, &[0.0, 0.0, 0.0, 1.0]))
        else {
            return unsupported("where the body's faces at the span's ends meet tangent");
        };
        let fa = |y: &[f64; 4]| rate(Vec2::new(y[0], y[1]), near);
        let fb = |y: &[f64; 4]| rate(Vec2::new(y[2], y[3]), far);
        // Into the far face's kept part: it starts on that face's grazing curve.
        let e = 1e-6;
        let step = |s: f64| std::array::from_fn::<f64, 4, _>(|k| y0[k] + s * e * t[k]);
        let dir = if fb(&step(1.0)) >= fb(&step(-1.0)) {
            t
        } else {
            t.map(|v| -v)
        };
        let mut left_near = false;
        let mut n = 0usize;
        let pts = tails::follow(&both, y0, dir, 2e-3 * ext, 50_000, &mut |y| {
            n += 1;
            if n > 4 && fa(y) < 0.0 {
                left_near = true;
                return Step::Stop;
            }
            if n > 4 && fb(y) < 0.0 {
                return Step::Stop;
            }
            Step::On
        });
        let Some(pts) = pts else {
            return unsupported("along the crossing of the body's faces at the span's ends");
        };
        let tr = Traced {
            f: &both,
            pts,
            straight: false,
        };
        let m = tr.pts.len();
        let across: &dyn Fn(&[f64; 4]) -> f64 = if left_near { &fa } else { &fb };
        if m < 2 || across(&tr.pts[m - 1]) >= 0.0 {
            return unsupported(
                "along a crossing of the body's faces at the span's ends that does not close",
            );
        }
        let Some(last) = tr.root(m - 2, across, 0.0) else {
            return unsupported(
                "where the body's faces at the span's ends cross at no place found",
            );
        };
        let mut pts = tr.pts;
        pts[m - 1] = last;
        let world = |y: &[f64; 4]| Some(pn.point(surface.eval(y[0], y[1])));
        let xe = world(&last).expect("a point of the face");
        let from = if left_near { far } else { near };
        let Some(j) = (0..pasts.len()).find(|&j| {
            j != i
                && !paired[j]
                && pasts[j].2 == from
                && ctx.pool[pasts[j].0].dist(xe) <= 1e-6 * ctx.size
        }) else {
            return unsupported(
                "where the body's faces at the span's ends cross to no crossing's end",
            );
        };
        paired[i] = true;
        paired[j] = true;
        let (curve, range) = fit_stretch(&both, &pts, &world, ctx.size, false)?;
        let ua: Vec<Vec2> = pts.iter().map(|y| Vec2::new(y[0], y[1])).collect();
        let ub: Vec<Vec2> = pts.iter().map(|y| Vec2::new(y[2], y[3])).collect();
        cuts.push((
            curve,
            range,
            (id, pasts[j].0),
            vec![
                (near, shift_uvs(&ua, dom.lo, surface)),
                (far, shift_uvs(&ub, dom.lo, surface)),
            ],
        ));
    }
    Ok(cuts)
}

/// The points `pts` of a plane image moved by whole periods so its middle lies in the range.
fn shift_into(pts: &[Vec2], lo: f64, period: Option<f64>) -> Vec<Vec2> {
    let Some(p) = period else {
        return pts.to_vec();
    };
    let mid = 0.5 * (pts[0].y + pts[pts.len() - 1].y);
    let k = ((mid - lo) / p).floor() * p;
    pts.iter().map(|q| Vec2::new(q.x, q.y - k)).collect()
}

/// A body face's places `uvs` moved by whole periods so their middle lies in its domain.
fn shift_uvs(uvs: &[Vec2], lo: Vec2, s: &Surface) -> Vec<Vec2> {
    let mid = (uvs[0] + uvs[uvs.len() - 1]) * 0.5;
    let ku = s
        .u_period()
        .map_or(0.0, |p| ((mid.x - lo.x) / p).floor() * p);
    let kv = s
        .v_period()
        .map_or(0.0, |p| ((mid.y - lo.y) / p).floor() * p);
    uvs.iter().map(|q| Vec2::new(q.x - ku, q.y - kv)).collect()
}

/// The double curve from the place where the crossing `leg` meets the face's grazing curve at an
/// end of the span, back to the swallowtail point it runs from: its two places in the plane, the
/// grazing curve's `A` and the crossing's `B`, one point `X` of the result (`ends.0`).
#[allow(clippy::too_many_arguments)]
fn double_from(
    ctx: &Ctx,
    sheet: &Sheet,
    map: &CharMap,
    plan: &mut Plan,
    leg: &Traced<2>,
    (x_id, end, tau): (usize, usize, f64),
    tails_at: &[Vec2],
    lines: &mut Lines,
    period: Option<f64>,
) -> Result<()> {
    let (lo, len) = (sheet.lo, sheet.len);
    let surface = map.surface_of();
    let b = sheet.at(*leg.pts.last().expect("a crossing has points"));
    let x_world = plan.points[x_id];
    let pose: Transform = ctx.pose(tau);
    let uv = surface.project(pose.inverse().point(x_world));
    let Some(xa) = map.coord(tau, uv) else {
        return unsupported("where the grazing curve's point has no place");
    };
    let xa = match period {
        Some(p) => near_turn(xa, b.y, p),
        None => xa,
    };
    let a = Vec2::new(tau, xa);
    match sheet.d1(a) {
        Some((p, _, _)) if p.dist(x_world) <= 1e-9 * ctx.size => {}
        _ => return unsupported("where the double curve's end is not on the grazing curve"),
    }
    let wrap = |x: f64| match period {
        Some(p) => lo.y + (x - lo.y).rem_euclid(p),
        None => x,
    };
    plan.splits.push(Split {
        host: Host::EndCurve(end),
        point: x_id,
        at: Some(Vec2::new(tau, wrap(xa))),
    });
    // The blown-up unknowns at the pair: a = m + ε·(cos θ, sin θ), b = m − ε·(…).
    let (za, zb) = (sheet.scaled(a), sheet.scaled(b));
    let m = [(za[0] + zb[0]) * 0.5, (za[1] + zb[1]) * 0.5];
    let d = [za[0] - zb[0], za[1] - zb[1]];
    let e = 0.5 * d[0].hypot(d[1]);
    let y0 = [m[0], m[1], d[1].atan2(d[0]), e];
    let dbl = tails::double(sheet);
    // Leaving the end line: `a` moves into the span.
    let Some(t) = tails::tangent(&dbl, &y0, &[0.0, 0.0, 0.0, -1.0]) else {
        return unsupported("where the double curve cannot leave the grazing curve");
    };
    let (s, c) = y0[2].sin_cos();
    let a_rate = t[0] + t[3] * c - y0[3] * s * t[2];
    let inward = if end == 0 { 1.0 } else { -1.0 };
    let dir = if a_rate * inward >= 0.0 {
        t
    } else {
        t.map(|v| -v)
    };
    let near_tail = 1e-3;
    let pts = tails::follow(&dbl, y0, dir, 2e-3, 50_000, &mut |y| {
        let (a, b) = tails::ends_of(sheet, y);
        let (sa, sb) = (sheet.scaled(a), sheet.scaled(b));
        if y[3] < near_tail || sa[0] < 0.0 || sa[0] > 1.0 || sb[0] < 0.0 || sb[0] > 1.0 {
            Step::Stop
        } else {
            Step::On
        }
    });
    let Some(mut pts) = pts else {
        return unsupported("along a double curve that cannot be followed");
    };
    let last = *pts.last().expect("a curve has points");
    if last[3] >= near_tail {
        return unsupported("along a double curve that leaves the span");
    }
    // The swallowtail point it runs to.
    let mid = sheet.at([last[0], last[1]]);
    let s_k = (0..tails_at.len()).min_by(|&i, &j| {
        let d = |t: Vec2| {
            let ty = period.map_or(t.y, |p| near_turn(t.y, mid.y, p));
            Vec2::new((t.x - mid.x) / len.x, (ty - mid.y) / len.y).norm()
        };
        d(tails_at[i]).total_cmp(&d(tails_at[j]))
    });
    let Some(s_k) = s_k else {
        return unsupported("along a double curve that runs to no swallowtail point");
    };
    if lines.reached[s_k] {
        return unsupported("where two double curves run to one swallowtail point");
    }
    let s_at = tails_at[s_k];
    let s_y = period.map_or(s_at.y, |p| near_turn(s_at.y, mid.y, p));
    let zs = sheet.scaled(Vec2::new(s_at.x, s_y));
    if (zs[0] - last[0]).hypot(zs[1] - last[1]) > 1e-2 {
        return unsupported("along a double curve that runs to no swallowtail point");
    }
    // The swallowtail point closes it, its direction the sheet's kernel there, the one of its two
    // senses the curve arrives along.
    pts.pop();
    let prev = *pts.last().expect("a curve has points");
    let Some(k) = sheet.kernel(Vec2::new(s_at.x, s_y)) else {
        return unsupported("at a swallowtail point with no kernel");
    };
    let th = k[1].atan2(k[0]);
    let th = th + ((prev[2] - th) / std::f64::consts::PI).round() * std::f64::consts::PI;
    if pts.len() < 4 || (prev[2] - th).abs() > 0.2 {
        return unsupported("along a double curve that does not settle into its swallowtail point");
    }
    pts.push([zs[0], zs[1], th, 0.0]);
    let traced = Traced {
        f: &dbl,
        pts,
        straight: true,
    };
    let mut cuts: Cuts<4> = Vec::new();
    let ha = |y: &[f64; 4]| tails::ends_of(sheet, y).0.y;
    let hb = |y: &[f64; 4]| tails::ends_of(sheet, y).1.y;
    if let Some(p) = period {
        crossings(&traced, &ha, lo.y, p, Host::Graze, &mut cuts)?;
        crossings(&traced, &hb, lo.y, p, Host::Graze, &mut cuts)?;
    }
    let qa = |y: &[f64; 4]| tails::ends_of(sheet, y).0;
    let qb = |y: &[f64; 4]| tails::ends_of(sheet, y).1;
    seam_crossings(&traced, &qa, map, &mut cuts)?;
    seam_crossings(&traced, &qb, map, &mut cuts)?;
    divide_crossings(&traced, &qa, lines, period, &mut cuts)?;
    divide_crossings(&traced, &qb, lines, period, &mut cuts)?;
    let parts = stretches(&traced, &mut cuts);
    let hosts: Vec<(Host, [f64; 4])> = cuts.iter().map(|c| (c.2, c.1)).collect();
    plan.points.push(
        sheet
            .d1(Vec2::new(s_at.x, s_at.y))
            .ok_or_else(|| Error::Numerical("a swallowtail point has no point".into()))?
            .0,
    );
    let s_id = plan.points.len() - 1;
    lines.reached[s_k] = true;
    lines.at[s_k].push((s_at.x, s_id));
    let n_tails = lines.tails.len();
    lines.at[n_tails + s_k].push((wrap(s_at.y), s_id));
    let world = |y: &[f64; 4]| sheet.d1(tails::ends_of(sheet, y).0).map(|d| d.0);
    let mut from = x_id;
    for (i, part) in parts.iter().enumerate() {
        let to = if i + 1 == parts.len() {
            s_id
        } else {
            let y = hosts[i].1;
            plan.points.push(
                world(&y)
                    .ok_or_else(|| Error::Numerical("a double curve's cut has no point".into()))?,
            );
            let id = plan.points.len() - 1;
            // A seam of the plane, or a dividing line, crossed by one of the two places: which,
            // read by which lies on it.
            let (a, b) = tails::ends_of(sheet, &y);
            let on = |q: Vec2| match hosts[i].0 {
                Host::Divide(k) => lines.holds(k, q, period, len),
                _ => {
                    period.is_some_and(|p| {
                        let r = (q.y - lo.y).rem_euclid(p);
                        r.min(p - r) <= 1e-9 * p
                    }) || on_seam(map, q)
                }
            };
            let q = if on(a) { a } else { b };
            match hosts[i].0 {
                Host::Divide(k) => {
                    let along = lines.along(k, q, &wrap);
                    lines.at[k].push((along, id));
                }
                _ => plan.splits.push(Split {
                    host: Host::Graze,
                    point: id,
                    at: Some(Vec2::new(q.x, wrap(q.y))),
                }),
            }
            id
        };
        let last = i + 1 == parts.len();
        let (curve, range) = fit_stretch(&dbl, part, &world, ctx.size, last)?;
        let ia: Vec<Vec2> = part.iter().map(|y| tails::ends_of(sheet, y).0).collect();
        let ib: Vec<Vec2> = part.iter().map(|y| tails::ends_of(sheet, y).1).collect();
        plan.stretches.push(Stretch {
            curve,
            range,
            ends: (from, to),
            images: vec![shift_into(&ia, lo.y, period), shift_into(&ib, lo.y, period)],
            cap: None,
            divide: false,
        });
        from = to;
    }
    Ok(())
}

/// The dividing lines' stretches, between the places the plan's curves cross them, the
/// swallowtail points they pass through, the places they cross each other and the plane's bounds:
/// the span's ends for a line of constant `x`, the seam of the plane (or its ends, where it does
/// not close) for one of constant `τ`. A stretch that crosses a cusp edge lies where the sweep
/// keeps nothing, and is left out.
fn divide(
    ctx: &Ctx,
    sheet: &Sheet,
    map: &CharMap,
    plan: &mut Plan,
    lines: &mut Lines,
    chains: &[Vec<Vec2>],
    period: Option<f64>,
) -> Result<()> {
    let (lo, len, span) = (sheet.lo, sheet.len, ctx.span);
    let per = period.unwrap_or(OPEN);
    let wrap = |x: f64| match period {
        Some(p) => lo.y + (x - lo.y).rem_euclid(p),
        None => x,
    };
    let n = lines.tails.len();
    let live: Vec<usize> = (0..n).filter(|&k| lines.reached[k]).collect();
    // Where the lines cross each other, away from their own points.
    for &k in &live {
        for &j in &live {
            if j == k {
                continue;
            }
            let (x, t) = (lines.tails[k].y, lines.tails[j].x);
            let Some(p) = ctx_point(ctx, map, t, x) else {
                return unsupported("where two dividing lines cross at no point");
            };
            plan.points.push(p);
            let id = plan.points.len() - 1;
            lines.at[k].push((t, id));
            lines.at[n + j].push((wrap(x), id));
        }
    }
    // A line's end where it meets the plane's bound: a cut of what lies there.
    let bound = |plan: &mut Plan, host: Host, q: Vec2| -> Result<usize> {
        let Some(p) = ctx_point(ctx, map, q.x, q.y) else {
            return unsupported("where a dividing line's end has no point");
        };
        plan.points.push(p);
        let id = plan.points.len() - 1;
        plan.splits.push(Split {
            host,
            point: id,
            at: Some(Vec2::new(q.x, wrap(q.y))),
        });
        Ok(id)
    };
    for &k in &live {
        for line in [k, n + k] {
            let (by_x, c) = lines.line(line);
            let mut at = lines.at[line].clone();
            if by_x {
                at.push((
                    span.0,
                    bound(plan, Host::EndCurve(0), Vec2::new(span.0, c))?,
                ));
                at.push((
                    span.1,
                    bound(plan, Host::EndCurve(1), Vec2::new(span.1, c))?,
                ));
            } else {
                let a = bound(plan, Host::Graze, Vec2::new(c, lo.y))?;
                let b = if period.is_some() {
                    a
                } else {
                    bound(plan, Host::Graze, Vec2::new(c, lo.y + len.y))?
                };
                at.push((lo.y, a));
                at.push((lo.y + len.y, b));
            }
            // Where the line crosses the face's seam along the parameter the plane does not hold.
            if let Some((i, slo, sp)) = map.seam() {
                let (s0, s1) = (at[at.len() - 2].0, at[at.len() - 1].0);
                let place = |s: f64| {
                    if by_x {
                        Vec2::new(s, c)
                    } else {
                        Vec2::new(c, s)
                    }
                };
                let value = |s: f64| {
                    let q = place(s);
                    map.uv(q.x, q.y).map(|uv| [uv.x, uv.y][i])
                };
                let m = 64;
                let Some(mut prev) = value(s0) else {
                    return unsupported("along a dividing line that leaves the face's map");
                };
                for j in 1..=m {
                    let (sa, sb) = (
                        s0 + (s1 - s0) * (j - 1) as f64 / m as f64,
                        s0 + (s1 - s0) * j as f64 / m as f64,
                    );
                    let Some(next) = value(sb).map(|v| near_turn(v, prev, sp)) else {
                        return unsupported("along a dividing line that leaves the face's map");
                    };
                    if (next - prev).abs() > 0.25 * sp {
                        return unsupported(
                            "along a dividing line on which the face's seam turns too fast",
                        );
                    }
                    let (ja, jb) = (((prev - slo) / sp).floor(), ((next - slo) / sp).floor());
                    if ja != jb {
                        let target = slo + ja.max(jb) * sp;
                        let start = prev;
                        let below = prev < target;
                        let (mut a, mut b) = (sa, sb);
                        for _ in 0..60 {
                            let mid = 0.5 * (a + b);
                            let v = value(mid).map_or(start, |v| near_turn(v, start, sp));
                            if (v < target) == below {
                                a = mid;
                            } else {
                                b = mid;
                            }
                        }
                        let s = 0.5 * (a + b);
                        let id = bound(plan, Host::Graze, place(s))?;
                        at.push((s, id));
                    }
                    prev = next;
                }
            }
            at.sort_by(|a, b| a.0.total_cmp(&b.0));
            // Where the cusp edges cross the line, along it.
            let mut folds: Vec<f64> = Vec::new();
            for ch in chains {
                for w in ch.windows(2) {
                    let (da, db, sa, sb) = if by_x {
                        (
                            near_turn(w[0].y, c, per) - c,
                            near_turn(w[1].y, c, per) - c,
                            w[0].x,
                            w[1].x,
                        )
                    } else {
                        (w[0].x - c, w[1].x - c, wrap(w[0].y), wrap(w[1].y))
                    };
                    if (da < 0.0) != (db < 0.0) && (sa - sb).abs() < 0.5 * per {
                        folds.push(sa + (sb - sa) * da / (da - db));
                    }
                }
            }
            let extent = if by_x { span.1 - span.0 } else { len.y };
            for w in at.windows(2) {
                let ((sa, ia), (sb, ib)) = (w[0], w[1]);
                if sb - sa <= 1e-12 * extent {
                    return unsupported(
                        "where a dividing line meets two of its curves at one place",
                    );
                }
                let near = 1e-9 * extent;
                if folds.iter().any(|&f| f > sa + near && f < sb - near) {
                    continue;
                }
                let q = |t: f64| {
                    let s = sa + (sb - sa) * t;
                    if by_x {
                        Vec2::new(s, c)
                    } else {
                        Vec2::new(c, s)
                    }
                };
                let ends = (plan.points[ia], plan.points[ib]);
                let failed = std::cell::Cell::new(false);
                let f = |t: f64| match ctx_point(ctx, map, q(t).x, q(t).y) {
                    Some(p) => p,
                    None => {
                        failed.set(true);
                        ends.0
                    }
                };
                let (curve, range) =
                    super::super::grazing::fit_exact(&f, (0.0, 1.0), ends, ctx.size)?;
                if failed.get() {
                    return unsupported("along a dividing line that leaves the face's map");
                }
                let m = 32;
                let img: Vec<Vec2> = (0..=m).map(|j| q(j as f64 / m as f64)).collect();
                plan.stretches.push(Stretch {
                    curve,
                    range,
                    ends: (ia, ib),
                    images: vec![shift_into(&img, lo.y, period)],
                    cap: None,
                    divide: true,
                });
            }
        }
    }
    snap_to_lines(plan, lines, period, len);
    Ok(())
}

/// Each place of the plan on a dividing line given that line's coordinate exactly, wherever a
/// stretch's image starts or ends there or a cut is made there. A line's points are found apart, a
/// swallowtail point by its own solve and a crossing by a root along a curve, and agree with the
/// line only to rounding: the faces either side would meet along a line that is not one, and a
/// sheet fitted through both values would have a span of no width there. Only a place within
/// rounding of the line is moved: of a double curve's two images, a point on a line ends only
/// one, the other ending at the place the sheet meets itself there.
fn snap_to_lines(plan: &mut Plan, lines: &Lines, period: Option<f64>, len: Vec2) {
    let mut exact: crate::hash::HashMap<usize, (Option<f64>, Option<f64>)> = Default::default();
    for (k, at) in lines.at.iter().enumerate() {
        let (by_x, c) = lines.line(k);
        for &(_, id) in at {
            let e = exact.entry(id).or_default();
            if by_x {
                e.1 = Some(c);
            } else {
                e.0 = Some(c);
            }
        }
    }
    let snap = |q: &mut Vec2, id: usize| {
        let Some(&(t, x)) = exact.get(&id) else {
            return;
        };
        if let Some(t) = t
            && (q.x - t).abs() <= 1e-9 * len.x
        {
            q.x = t;
        }
        if let Some(x) = x {
            let on = match period {
                Some(p) => x + ((q.y - x) / p).round() * p,
                None => x,
            };
            if (q.y - on).abs() <= 1e-9 * len.y {
                q.y = on;
            }
        }
    };
    for s in &mut plan.stretches {
        for img in &mut s.images {
            let last = img.len() - 1;
            snap(&mut img[0], s.ends.0);
            snap(&mut img[last], s.ends.1);
        }
    }
    for sp in &mut plan.splits {
        if let Some(q) = &mut sp.at {
            snap(q, sp.point);
        }
    }
}

/// The sweep's point at `(τ, x)` of the face's plane.
fn ctx_point(ctx: &Ctx, map: &CharMap, tau: f64, x: f64) -> Option<Point3> {
    Some(ctx.pose(tau).point(map.point(tau, x)?))
}

/// A cut across the body's face `face` where the span starts (`end` 0) or ends (1): its piece and
/// its places on the face, along the piece's parameter.
pub(super) struct Chord {
    pub end: usize,
    pub face: usize,
    pub piece: usize,
    pub uvs: Vec<Vec2>,
}

/// A stretch of a plan made part of the result: its piece, its ends' vertices, its places in the
/// face's plane, and whether it runs along a dividing line ([`Stretch::divide`]).
pub(super) struct Made {
    pub piece: usize,
    pub ends: (usize, usize),
    pub images: Vec<Vec<Vec2>>,
    pub divide: bool,
}

/// A plan made part of the result: its new stretches; each cut vertex's place in the plane; the
/// places on the cusp edges.
pub(super) struct Applied {
    pub stretches: Vec<Made>,
    pub at: crate::hash::HashMap<usize, Vec2>,
    pub folds: Vec<Vec2>,
    /// The plan's [`Plan::pasts`], their points made vertices.
    pub pasts: Vec<(usize, Vec2, usize)>,
}

/// The stretches piece `p` is cut into, in order along it, or `p` itself.
pub(super) fn leaves(ctx: &Ctx, p: usize) -> Vec<usize> {
    match ctx.subs.get(&p) {
        Some(l) => l.iter().flat_map(|&q| leaves(ctx, q)).collect(),
        None => vec![p],
    }
}

/// The plan's vertices, pieces and cuts added to the result being built.
pub(super) fn apply(ctx: &mut Ctx, f: usize, plan: Plan) -> Result<Applied> {
    let ids: Vec<usize> = plan.points.iter().map(|&p| ctx.vertex(p)).collect();
    let mut stretches = Vec::new();
    for s in plan.stretches {
        ctx.pieces.push(super::sew::PieceGeom {
            curve: Some(std::rc::Rc::new(s.curve)),
            range: s.range,
            v0: ids[s.ends.0],
            v1: ids[s.ends.1],
            tol: crate::tol::LINEAR,
        });
        let piece = ctx.pieces.len() - 1;
        if let Some((end, uvs)) = s.cap {
            ctx.chords.push(Chord {
                end,
                face: f,
                piece,
                uvs,
            });
        }
        stretches.push(Made {
            piece,
            ends: (ids[s.ends.0], ids[s.ends.1]),
            images: s.images,
            divide: s.divide,
        });
    }
    let np0 = ctx.cut0.pieces.len();
    // The pieces each cut may fall on.
    let mut cuts: crate::hash::HashMap<usize, Vec<(f64, usize)>> = Default::default();
    let mut at = crate::hash::HashMap::default();
    for sp in &plan.splits {
        let p = plan.points[sp.point];
        let candidates: Vec<usize> = match sp.host {
            Host::EndCurve(e) => {
                let (cut, shift) = if e == 0 {
                    (&ctx.cut0, 0)
                } else {
                    (&ctx.cut1, np0)
                };
                cut.curves[f].iter().map(|&q| q + shift).collect()
            }
            Host::Graze => ctx
                .grazes
                .iter()
                .filter(|g| g.face == f)
                .map(|g| g.piece)
                .collect(),
            Host::CapEdge(e) => {
                let (cut, shift) = if e == 0 {
                    (&ctx.cut0, 0)
                } else {
                    (&ctx.cut1, np0)
                };
                let own: crate::hash::HashSet<usize> = cut.curves[f].iter().copied().collect();
                cut.parts
                    .iter()
                    .filter(|part| part.face == f)
                    .flat_map(|part| part.loops.iter().flatten())
                    .filter(|tr| !own.contains(&tr.piece))
                    .map(|tr| tr.piece + shift)
                    .collect()
            }
            Host::Divide(_) => {
                return Err(Error::Numerical(
                    "a dividing line cuts no piece made".into(),
                ));
            }
        };
        let mut best: Option<(f64, usize, f64)> = None;
        for q in candidates.into_iter().flat_map(|q| leaves(ctx, q)) {
            let pg = &ctx.pieces[q];
            let Some(c) = &pg.curve else {
                continue;
            };
            let (lo, hi) = (pg.range.0.min(pg.range.1), pg.range.0.max(pg.range.1));
            let t = c.project(p, lo, hi);
            let d = c.eval(t).dist(p);
            if best.is_none_or(|b| d < b.0) {
                best = Some((d, q, t));
            }
        }
        let Some((d, q, t)) = best else {
            return Err(Error::Numerical("a fold's cut falls on no piece".into()));
        };
        // The piece is fitted to within a tenth of the tolerance of the curve it follows, which the
        // cut lies on exactly.
        if d > crate::tol::LINEAR {
            return Err(Error::Numerical(format!(
                "a fold's cut falls {d:e} off the piece it cuts"
            )));
        }
        // A cut at a piece's end would be its end vertex.
        let pg = &ctx.pieces[q];
        let span = (pg.range.1 - pg.range.0).abs();
        if (t - pg.range.0).abs() <= 1e-12 * span || (t - pg.range.1).abs() <= 1e-12 * span {
            return Err(Error::Numerical(
                "a fold's cut falls at a piece's end".into(),
            ));
        }
        cuts.entry(q).or_default().push((t, ids[sp.point]));
        if let Some(a) = sp.at {
            at.insert(ids[sp.point], a);
        }
    }
    let mut cuts: Vec<(usize, Vec<(f64, usize)>)> = cuts.into_iter().collect();
    cuts.sort_by_key(|c| c.0);
    for (q, mut list) in cuts {
        let pg = ctx.pieces[q].clone();
        let forward = pg.range.1 >= pg.range.0;
        list.sort_by(|a, b| {
            if forward {
                a.0.total_cmp(&b.0)
            } else {
                b.0.total_cmp(&a.0)
            }
        });
        let mut subs = Vec::new();
        let mut from = (pg.range.0, pg.v0);
        for (t, v) in list.into_iter().chain(std::iter::once((pg.range.1, pg.v1))) {
            ctx.pieces.push(super::sew::PieceGeom {
                curve: pg.curve.clone(),
                range: (from.0, t),
                v0: from.1,
                v1: v,
                tol: pg.tol,
            });
            subs.push(ctx.pieces.len() - 1);
            from = (t, v);
        }
        ctx.subs.insert(q, subs);
    }
    Ok(Applied {
        stretches,
        at,
        folds: plan.folds,
        pasts: plan
            .pasts
            .iter()
            .map(|&(p, uv, e)| (ids[p], uv, e))
            .collect(),
    })
}

/// Each trim of `face` along a piece the fins' curves cut, cut there as the piece was.
pub(super) fn expand(ctx: &Ctx, face: &mut super::sew::OutFace) {
    let s = face.surface.clone();
    for lp in &mut face.loops {
        let mut out = Vec::with_capacity(lp.len());
        for tr in lp.drain(..) {
            let subs = leaves(ctx, tr.piece);
            if subs.len() == 1 && subs[0] == tr.piece {
                out.push(tr);
                continue;
            }
            let n = 64;
            let poly = tr.polyline(&s, n);
            let uv_at = |t: f64| {
                let f = ((t - tr.t0) / (tr.t1 - tr.t0)).clamp(0.0, 1.0);
                let j = (f * n as f64).round() as usize;
                tr.uv(&s, t, poly[j.min(n)])
            };
            let going = tr.forward;
            let mut part: Vec<_> = subs
                .iter()
                .map(|&q| {
                    let pg = &ctx.pieces[q];
                    let (t0, t1, v0, v1) = if going {
                        (pg.range.0, pg.range.1, pg.v0, pg.v1)
                    } else {
                        (pg.range.1, pg.range.0, pg.v1, pg.v0)
                    };
                    let uv0 = if v0 == tr.v0 { tr.uv0 } else { uv_at(t0) };
                    let uv1 = if v1 == tr.v1 { tr.uv1 } else { uv_at(t1) };
                    crate::boolean::domain::Trim {
                        piece: q,
                        t0,
                        t1,
                        uv0,
                        uv1,
                        v0,
                        v1,
                        ..tr.clone()
                    }
                })
                .collect();
            if !going {
                part.reverse();
            }
            out.extend(part);
        }
        *lp = out;
    }
}

/// The part `face` of a body's face at an end of the span cut along the fins' `chords` across it:
/// its regions but those beside a stretch of grazing curve no kept swept face runs along.
/// The regions a face of one loop is cut into by chords that run across it from one node of its
/// boundary to another, alone or joined end to end at nodes inside it where just two meet, read
/// from where each such run ends alone: a run splits the loop that holds both its ends in two, the
/// way along the loop from one end to the other closed by the run back. The first `along` links
/// are the loop's, in order; the rest are the chords; nodes from `bound` on are inside the face.
///
/// Where a chord meets the boundary tangentially, as a crossing with the body does where it leaves
/// a cusp edge's end on the grazing curve, the order of the links round that node cannot be read
/// from their polylines: near the node the chord lies closer to the curve than any polyline of the
/// curve does. The ends settle it without that order. `None` where they do not: a node inside the
/// face where other than two chords meet, a run that closes on itself or ends twice at one node,
/// ends that no single loop holds both of, or a loop left with no area.
pub(super) fn split_by_ends(
    links: &[super::graph::Link],
    bound: usize,
    along: usize,
) -> Option<Vec<super::graph::Region>> {
    let start = |&(k, fwd): &(usize, bool)| if fwd { links[k].a } else { links[k].b };
    let run_rev = |r: &[(usize, bool)]| -> Vec<(usize, bool)> {
        r.iter().rev().map(|&(k, fwd)| (k, !fwd)).collect()
    };
    let area = |lp: &[(usize, bool)]| {
        let mut pts: Vec<Vec2> = Vec::new();
        for &(k, fwd) in lp {
            let l = &links[k].pts;
            if fwd {
                pts.extend(l.iter().copied());
            } else {
                pts.extend(l.iter().rev().copied());
            }
        }
        let n = pts.len();
        (0..n).map(|i| pts[i].cross(pts[(i + 1) % n])).sum::<f64>()
    };
    let mut first: Vec<(usize, bool)> = (0..along).map(|k| (k, true)).collect();
    // Counter-clockwise in the plane, as the regions of the parameter graph run.
    if area(&first) < 0.0 {
        first.reverse();
        for e in &mut first {
            e.1 = !e.1;
        }
    }
    // The chords joined into runs from the boundary to the boundary.
    let chords: Vec<usize> = (along..links.len()).collect();
    let at_node = |n: usize| -> Vec<usize> {
        chords
            .iter()
            .copied()
            .filter(|&c| links[c].a == n || links[c].b == n)
            .collect()
    };
    let mut used = vec![false; links.len()];
    // A run's ends and its links in order, each with whether it runs from `a` to `b`.
    type Run = (usize, usize, Vec<(usize, bool)>);
    let mut runs: Vec<Run> = Vec::new();
    for &c0 in &chords {
        if used[c0] {
            continue;
        }
        // Walk back from `c0` to a boundary end, then forward from there to the other.
        let (mut c, mut n) = (c0, links[c0].a);
        let mut steps = 0;
        while n >= bound {
            let here = at_node(n);
            if here.len() != 2 {
                return None;
            }
            c = if here[0] == c { here[1] } else { here[0] };
            n = if links[c].a == n {
                links[c].b
            } else {
                links[c].a
            };
            steps += 1;
            if steps > chords.len() {
                return None;
            }
        }
        let start_node = n;
        let mut run = Vec::new();
        loop {
            if used[c] {
                return None;
            }
            used[c] = true;
            let fwd = links[c].a == n;
            run.push((c, fwd));
            n = if fwd { links[c].b } else { links[c].a };
            if n < bound {
                break;
            }
            let here = at_node(n);
            if here.len() != 2 {
                return None;
            }
            c = if here[0] == c { here[1] } else { here[0] };
        }
        runs.push((start_node, n, run));
    }
    let mut loops = vec![first];
    for (a, b, run) in runs {
        if a == b {
            return None;
        }
        let at = |lp: &[(usize, bool)], n: usize| {
            let mut hits = lp.iter().enumerate().filter(|(_, e)| start(e) == n);
            let first = hits.next().map(|(i, _)| i);
            first.filter(|_| hits.next().is_none())
        };
        let mut holding = loops
            .iter()
            .enumerate()
            .filter_map(|(i, lp)| Some((i, at(lp, a)?, at(lp, b)?)));
        let (i, ia, ib) = holding.next()?;
        if holding.next().is_some() {
            return None;
        }
        let lp = loops.swap_remove(i);
        let n = lp.len();
        let run_of = |from: usize, to: usize| -> Vec<(usize, bool)> {
            let len = (to + n - from) % n;
            (0..len).map(|j| lp[(from + j) % n]).collect()
        };
        let back: Vec<(usize, bool)> = run_rev(&run);
        let mut one = run_of(ia, ib);
        one.extend(back);
        let mut two = run_of(ib, ia);
        two.extend(run.iter().copied());
        loops.push(one);
        loops.push(two);
    }
    if loops.iter().any(|lp| area(lp) <= 0.0) {
        return None;
    }
    Some(
        loops
            .into_iter()
            .map(|lp| super::graph::Region { loops: vec![lp] })
            .collect(),
    )
}

pub(super) fn cut_cap(
    ctx: &Ctx,
    face: &super::sew::OutFace,
    chords: &[&Chord],
) -> Result<Vec<super::sew::OutFace>> {
    use super::graph::{self, Link};
    use crate::boolean::domain::{Trim, UvMap};
    let s = &face.surface;
    let mut nodes: Vec<Vec2> = Vec::new();
    let mut ids: Vec<usize> = Vec::new();
    let node = |p: Vec2, id: usize, nodes: &mut Vec<Vec2>, ids: &mut Vec<usize>| -> usize {
        if let Some(k) = (0..nodes.len()).find(|&k| ids[k] == id && nodes[k].dist(p) <= 1e-6) {
            return k;
        }
        nodes.push(p);
        ids.push(id);
        nodes.len() - 1
    };
    enum Stands {
        Bound(Trim),
        Chord(usize),
    }
    let mut links: Vec<Link> = Vec::new();
    let mut stands: Vec<Stands> = Vec::new();
    for tr in face.loops.iter().flatten() {
        let a = node(tr.uv0, tr.v0, &mut nodes, &mut ids);
        let b = node(tr.uv1, tr.v1, &mut nodes, &mut ids);
        let mut pts = tr.polyline(s, tr.steps());
        let last = pts.len() - 1;
        pts[0] = nodes[a];
        pts[last] = nodes[b];
        links.push(Link { a, b, pts });
        stands.push(Stands::Bound(tr.clone()));
    }
    // A chord's end is the boundary's node of its vertex nearest its place: on a seam, the one
    // on the chord's side. Two chords meet inside the face at a node of their own.
    let bound = nodes.len();
    let end_node =
        |p: Vec2, id: usize, nodes: &mut Vec<Vec2>, ids: &mut Vec<usize>| -> Result<usize> {
            let near = |k: &usize| nodes[*k].dist(p) <= 1e-6 * (1.0 + p.norm());
            let on: Vec<usize> = (0..nodes.len()).filter(|&k| ids[k] == id).collect();
            if on.iter().any(|&k| k < bound) {
                return on
                    .into_iter()
                    .filter(|&k| k < bound)
                    .min_by(|&a, &b| nodes[a].dist(p).total_cmp(&nodes[b].dist(p)))
                    .filter(near)
                    .ok_or_else(|| {
                        Error::Numerical("a fold's cut across a face ends off its boundary".into())
                    });
            }
            match on.first() {
                Some(&k) if near(&k) => Ok(k),
                Some(_) => Err(Error::Numerical(
                    "two of a fold's cuts across a face meet at different places".into(),
                )),
                None => {
                    nodes.push(p);
                    ids.push(id);
                    Ok(nodes.len() - 1)
                }
            }
        };
    for (c, ch) in chords.iter().enumerate() {
        let pg = &ctx.pieces[ch.piece];
        let a = end_node(ch.uvs[0], pg.v0, &mut nodes, &mut ids)?;
        let b = end_node(ch.uvs[ch.uvs.len() - 1], pg.v1, &mut nodes, &mut ids)?;
        let mut pts = ch.uvs.clone();
        let last = pts.len() - 1;
        pts[0] = nodes[a];
        pts[last] = nodes[b];
        links.push(Link { a, b, pts });
        stands.push(Stands::Chord(c));
    }
    let (mut lo, mut hi) = (
        Vec2::new(f64::INFINITY, f64::INFINITY),
        Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
    );
    for p in links.iter().flat_map(|l| l.pts.iter()) {
        lo = Vec2::new(lo.x.min(p.x), lo.y.min(p.y));
        hi = Vec2::new(hi.x.max(p.x), hi.y.max(p.y));
    }
    let reach = 1e-3 * (hi.x - lo.x).min(hi.y - lo.y).max(1e-300);
    let split = (face.loops.len() == 1)
        .then(|| split_by_ends(&links, bound, face.loops[0].len()))
        .flatten();
    let regions = split.map_or_else(|| graph::regions(&nodes, &links, reach), Ok)?;
    let mut out = Vec::new();
    for region in &regions {
        let beside_dropped = region.loops.iter().flatten().any(
            |&(k, _)| matches!(&stands[k], Stands::Bound(tr) if ctx.dropped.contains(&tr.piece)),
        );
        if beside_dropped {
            continue;
        }
        let mut loops = Vec::with_capacity(region.loops.len());
        for lp in &region.loops {
            let mut trims = Vec::with_capacity(lp.len());
            for &(k, dir) in lp {
                let tr = match &stands[k] {
                    Stands::Bound(tr) => tr.clone(),
                    Stands::Chord(c) => {
                        let pg = &ctx.pieces[chords[*c].piece];
                        Trim {
                            piece: chords[*c].piece,
                            forward: true,
                            curve: pg.curve.clone(),
                            pole: ctx.pool[pg.v0],
                            t0: pg.range.0,
                            t1: pg.range.1,
                            map: UvMap::Projected,
                            uv0: links[k].pts[0],
                            uv1: links[k].pts[links[k].pts.len() - 1],
                            v0: pg.v0,
                            v1: pg.v1,
                        }
                    }
                };
                trims.push(if dir { tr } else { tr.reversed() });
            }
            // Loops run counter-clockwise in the plane on a face that is not reversed.
            if face.reversed {
                trims.reverse();
                for t in &mut trims {
                    *t = t.reversed();
                }
            }
            loops.push(trims);
        }
        out.push(super::sew::OutFace {
            surface: face.surface.clone(),
            reversed: face.reversed,
            names: face.names.clone(),
            loops,
            memo: None,
            side: face.side,
        });
    }
    Ok(out)
}
