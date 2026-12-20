//! Lofts: a solid through a sequence of planar sections, each side face a B-spline surface skinned
//! across them (a plane where a ruled side is flat). Faces are `start` and `end` on the first and
//! last sections and `side` for the rest.
//!
//! By default each loop is matched with the loop at its place in every other section:
//! loops turned to run the same way about the loft, edge `i` to edge `i` when every section has as
//! many, otherwise every section split at the polar angles of every other's vertices. Each column
//! of matched edges is brought to one degree and knot vector, and its control points are carried
//! across the sections: linearly when ruled or with two sections, otherwise by the lowest-degree
//! Bézier through the first and last sections that fits the others within the linear tolerance.
//! With an end condition ([`loft_with`]) they are carried by a cubic spline instead.
//! [Connections](LoftOptions::connect) replace the default matching.
//! A [path](LoftOptions::along) carries sections along a curve in its rotation-minimizing frame.

mod developable;
mod guide;
mod path;
pub(crate) mod rail;
mod skin;
#[cfg(test)]
mod tests;

use std::f64::consts::TAU;

pub use developable::loft_developable;
pub use guide::{Guide, loft_guided};
use rail::{Across, Hom, Rail, point};
use skin::{Band, CapEdge};

use crate::{
    Error, Result,
    boolean::csi::curve_curve,
    check,
    error::invalid,
    geom::{
        Curve, Line, NurbsSurface, Plane, Surface,
        bernstein::{bernstein_roots, binomial},
    },
    math::{Frame, Point3, Vec2, Vec3},
    profile::{Names, Profile, ProfileLoop},
    tol,
    topo::{Brep, CoedgeSpec, EdgeId, FaceId, FaceName, PCurve},
};

/// The highest degree a smooth loft takes across its sections.
const MAX_ACROSS_DEGREE: usize = 8;

/// One section: a profile on a plane, its outer loop and each hole lofted.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Section {
    pub profile: Profile,
    pub frame: Frame,
}

impl Section {
    pub const fn new(profile: Profile, frame: Frame) -> Section {
        Section { profile, frame }
    }
}

/// How a smooth loft's sides leave its first section or reach its last.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum EndCondition {
    /// When the other end is set, a natural end with zero second derivative in the cubic fit.
    /// When both ends are free, the loft uses its usual fit.
    #[default]
    Free,
    /// Select the cubic fit even when neither end has a prescribed tangent.
    /// The second derivative in homogeneous coordinates is zero at this end.
    Natural,
    /// Square to the section's plane and pointing along the loft.
    Normal {
        /// A finite positive multiple of the mean length of the matched control points'
        /// polylines across the sections, over all loops, per unit of normalized parameter.
        magnitude: f64,
    },
}

/// End conditions, connections, guides and a path for [`loft_with`].
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct LoftOptions {
    /// How the sides leave the first section.
    pub start: EndCondition,
    /// How the sides reach the last section. A loft to a point takes none.
    pub end: EndCondition,
    /// Finite, strictly increasing parameters, one per section and one for the apex if present.
    /// Normalized to `[0, 1]` and shared by every loop. By default each loop uses chord length
    /// or, for guided loops, the mean guide parameters.
    pub parameters: Option<Vec<f64>>,
    /// Each connection gives one point on each section's outline in order. The side edges follow
    /// those points. Omit the apex from the points.
    pub connections: Vec<Vec<Point3>>,
    /// Curves followed by individual side edges, as in [`loft_guided`].
    pub guides: Vec<Guide>,
    /// A curve the sides follow, and the range of it from the first section to the last.
    pub path: Option<(Curve, (f64, f64))>,
}

impl LoftOptions {
    /// These options with [`start`](LoftOptions::start) set to `start`.
    pub fn start(self, start: EndCondition) -> LoftOptions {
        LoftOptions { start, ..self }
    }

    /// These options with [`end`](LoftOptions::end) set to `end`.
    pub fn end(self, end: EndCondition) -> LoftOptions {
        LoftOptions { end, ..self }
    }

    /// Set the [section parameters](LoftOptions::parameters) of a smooth loft.
    pub fn parameters(mut self, parameters: Vec<f64>) -> LoftOptions {
        self.parameters = Some(parameters);
        self
    }

    /// These options with `points` added to [`connections`](LoftOptions::connections).
    pub fn connect(mut self, points: Vec<Point3>) -> LoftOptions {
        self.connections.push(points);
        self
    }

    /// These options with `guide` added to [`guides`](LoftOptions::guides).
    pub fn guide(mut self, guide: Guide) -> LoftOptions {
        self.guides.push(guide);
        self
    }

    /// These options with [`path`](LoftOptions::path) set to `path` over `range`.
    pub fn along(self, path: Curve, range: (f64, f64)) -> LoftOptions {
        LoftOptions {
            path: Some((path, range)),
            ..self
        }
    }
}

/// A stretch of a 3-D curve, from parameter `t0` to `t1` in either order.
#[derive(Clone, Debug)]
struct Piece {
    curve: Curve,
    t0: f64,
    t1: f64,
    straight: bool,
    /// A vertex standing for an edge of another section: `curve` is a line through it and
    /// `t0 = t1 = 0`.
    point: bool,
    /// The names of the profile edge this is, or is a part of.
    names: Names,
}

impl Piece {
    fn point(p: Point3) -> Piece {
        Piece {
            curve: Curve::Line(Line {
                origin: p,
                dir: Vec3::X,
            }),
            t0: 0.0,
            t1: 0.0,
            straight: false,
            point: true,
            names: Names::new(),
        }
    }

    fn param(&self, s: f64) -> f64 {
        self.t0 + (self.t1 - self.t0) * s
    }

    fn at(&self, s: f64) -> Point3 {
        self.curve.eval(self.param(s))
    }

    fn project(&self, p: Point3) -> Option<f64> {
        let t = self
            .curve
            .project(p, self.t0.min(self.t1), self.t0.max(self.t1));
        (self.curve.eval(t).dist(p) <= tol::LINEAR).then_some(t)
    }

    fn split(&self, s: f64) -> (Piece, Piece) {
        let tm = self.param(s);
        (
            Piece {
                t1: tm,
                ..self.clone()
            },
            Piece {
                t0: tm,
                ..self.clone()
            },
        )
    }
}

/// A section's outer loop in 3-D, running counter-clockwise about the loft direction.
struct Ring {
    pieces: Vec<Piece>,
    /// The section plane, `z` along the loft.
    frame: Frame,
    center: Point3,
}

fn centroid(lp: &ProfileLoop) -> Vec2 {
    let p = lp.polygon();
    let (mut a, mut cx, mut cy) = (0.0, 0.0, 0.0);
    for i in 0..p.len() {
        let (q, r) = (p[i], p[(i + 1) % p.len()]);
        let c = q.cross(r);
        a += c;
        cx += (q.x + r.x) * c;
        cy += (q.y + r.y) * c;
    }
    Vec2::new(cx / (3.0 * a), cy / (3.0 * a))
}

fn ring(s: &Section, lp: &ProfileLoop, along: Vec3) -> Result<Ring> {
    let mut lp = lp.clone();
    let c = centroid(&lp);
    let mut frame = s.frame;
    if frame.z.dot(along) < 0.0 {
        lp.reverse();
        frame = Frame::new(frame.origin, -frame.z, frame.x)?;
    }
    let pieces = lp
        .segments
        .iter()
        .map(|seg| {
            let placed = seg.segment.place(&s.frame);
            let (t0, t1) = if placed.forward {
                placed.range
            } else {
                (placed.range.1, placed.range.0)
            };
            Piece {
                straight: matches!(placed.curve, Curve::Line(_)),
                point: false,
                names: seg.names.clone(),
                curve: placed.curve,
                t0,
                t1,
            }
        })
        .collect();
    Ok(Ring {
        pieces,
        frame,
        center: s.frame.at(c.x, c.y),
    })
}

/// A vertex angle closer than this to another is the same angle.
const SAME_ANGLE: f64 = 1e-9;

fn angle_dist(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(TAU);
    d.min(TAU - d)
}

impl Ring {
    /// The polar angle of `p` about the section's centre, from `x0` projected into its plane.
    fn angle(&self, p: Point3, x0: Vec3) -> f64 {
        let z = self.frame.z;
        let x = (x0 - z * x0.dot(z)).unit().unwrap_or(self.frame.x);
        let y = z.cross(x);
        let d = p - self.center;
        d.dot(y).atan2(d.dot(x)).rem_euclid(TAU)
    }

    /// Splits the pieces at each of `angles` that is not already a vertex. Each piece must turn
    /// steadily forward about the centre.
    fn split_at(&mut self, angles: &[f64], x0: Vec3) -> Result<()> {
        let mut out = Vec::new();
        for piece in &self.pieces {
            let a0 = self.angle(piece.at(0.0), x0);
            let samples = 64;
            let mut prev = 0.0;
            let mut turn = Vec::with_capacity(samples + 1);
            turn.push(0.0);
            for i in 1..=samples {
                let a = self.angle(piece.at(i as f64 / samples as f64), x0);
                let mut d = (a - a0).rem_euclid(TAU);
                if i == samples && d < SAME_ANGLE {
                    d = TAU;
                }
                if d + SAME_ANGLE < prev {
                    return Err(Error::Unsupported(
                        "lofting sections with different edge counts that are not star-shaped \
                         about their centres"
                            .into(),
                    ));
                }
                prev = d;
                turn.push(d);
            }
            let total = prev;
            let mut cuts: Vec<f64> = angles
                .iter()
                .map(|&a| (a - a0).rem_euclid(TAU))
                .filter(|&d| d > SAME_ANGLE && d < total - SAME_ANGLE)
                .collect();
            cuts.sort_by(f64::total_cmp);
            let mut rest = piece.clone();
            let mut done = 0.0;
            for d in cuts {
                let i = turn.partition_point(|&t| t < d).clamp(1, samples);
                let (mut lo, mut hi) = ((i - 1) as f64 / samples as f64, i as f64 / samples as f64);
                for _ in 0..80 {
                    let mid = 0.5 * (lo + hi);
                    let dm = (self.angle(piece.at(mid), x0) - a0).rem_euclid(TAU);
                    if dm < d { lo = mid } else { hi = mid }
                }
                let s = 0.5 * (lo + hi);
                let local = (s - done) / (1.0 - done);
                let (a, b) = rest.split(local);
                out.push(a);
                rest = b;
                done = s;
            }
            out.push(rest);
        }
        self.pieces = out;
        Ok(())
    }

    fn starts(&self) -> Vec<Point3> {
        self.pieces.iter().map(|p| p.at(0.0)).collect()
    }

    /// Starts a ring of one circle or ellipse at `p`, a point of it, so its seam is no vertex of
    /// its own.
    fn seam_at(&mut self, p: Point3) {
        let [piece] = &mut self.pieces[..] else {
            return;
        };
        if !matches!(piece.curve, Curve::Circle(_) | Curve::Ellipse(_)) {
            return;
        }
        if let Some(t) = piece.project(p) {
            let turn = piece.t1 - piece.t0;
            piece.t0 = t;
            piece.t1 = t + turn;
        }
    }

    fn vertex_index(&self, p: Point3) -> Option<usize> {
        self.pieces
            .iter()
            .position(|piece| piece.at(0.0).dist(p) <= tol::LINEAR)
    }

    fn vertex_at(&mut self, p: Point3) -> bool {
        if self.vertex_index(p).is_some() {
            return true;
        }
        for (i, piece) in self.pieces.iter().enumerate() {
            if let Some(t) = piece.project(p) {
                let (a, b) = piece.split((t - piece.t0) / (piece.t1 - piece.t0));
                self.pieces.splice(i..=i, [a, b]);
                return true;
            }
        }
        false
    }
}

/// Match from the first connection. Every later connection must then name the same column.
fn connect_rings(rings: &mut [Ring], connections: &[Vec<Point3>]) -> Result<Vec<usize>> {
    let mut first_indices = Vec::new();
    let mut first_count = 0;
    let mut unequal = false;
    let mut uneven_stretches = false;
    let mut crossed = false;
    for (s, ring) in rings.iter_mut().enumerate() {
        ring.seam_at(connections[0][s]);
        for points in connections {
            if !ring.vertex_at(points[s]) {
                return invalid("a loft connection's point is off its section");
            }
        }
        let index = |ring: &Ring, p| {
            ring.vertex_index(p).ok_or_else(|| {
                Error::InvalidInput("a loft connection's point is off its section".into())
            })
        };
        let first = index(ring, connections[0][s])?;
        ring.pieces.rotate_left(first);
        let indices: Vec<_> = connections
            .iter()
            .map(|points| index(ring, points[s]))
            .collect::<Result<_>>()?;
        if s == 0 {
            first_indices = indices;
            first_count = ring.pieces.len();
        } else {
            unequal |= ring.pieces.len() != first_count;
            if indices != first_indices {
                uneven_stretches = true;
                for (i, (&a, &b)) in first_indices.iter().zip(&indices).enumerate() {
                    crossed |= first_indices[..i]
                        .iter()
                        .zip(&indices[..i])
                        .any(|(c, d)| a.cmp(c) != b.cmp(d));
                }
            }
        }
    }
    if crossed && !unequal {
        return invalid("a loft's connections cross between sections");
    }
    if unequal || uneven_stretches {
        return Err(Error::Unsupported(
            "a loft with connections between stretches of different edge counts".into(),
        ));
    }
    first_indices.sort_unstable();
    first_indices.dedup();
    Ok(first_indices)
}

/// Matches every ring's pieces one to one, in order.
fn match_rings(rings: &mut [Ring]) -> Result<()> {
    let k = rings[0].pieces.len();
    if rings.iter().all(|r| r.pieces.len() == k) {
        // Vertices about their section's centre, read two ways, and the shift that fits either
        // best wins: along world axes (one outline drawn on planes whose axes differ, or on a
        // plane facing back down the loft), or along the section's own axes (a section carried
        // with its frame, as a helical gear's tooth space turned about the gear's axis, moves
        // further between sections than it is wide). On a tie the world reading wins, as it turns
        // the loft least.
        let offsets = |r: &Ring| -> (Vec<Vec3>, Vec<Vec3>) {
            r.starts()
                .into_iter()
                .map(|p| {
                    let d = p - r.center;
                    (d, Vec3::new(d.dot(r.frame.x), d.dot(r.frame.y), 0.0))
                })
                .unzip()
        };
        for i in 1..rings.len() {
            let (prev_w, prev_l) = offsets(&rings[i - 1]);
            let (cur_w, cur_l) = offsets(&rings[i]);
            let mut costs = Vec::with_capacity(2 * k);
            for (prev, cur) in [(&prev_w, &cur_w), (&prev_l, &cur_l)] {
                for shift in 0..k {
                    let c: f64 = (0..k)
                        .map(|j| (prev[j] - cur[(j + shift) % k]).norm())
                        .sum();
                    costs.push(c);
                }
            }
            let least = costs.iter().copied().fold(f64::INFINITY, f64::min);
            let best = costs
                .iter()
                .position(|&c| c <= least + k as f64 * tol::LINEAR)
                .map_or(0, |at| at % k);
            rings[i].pieces.rotate_left(best);
        }
        return Ok(());
    }
    let x0 = rings[0].frame.x;
    let mut all: Vec<f64> = rings
        .iter()
        .flat_map(|r| r.starts().into_iter().map(|p| r.angle(p, x0)))
        .collect();
    all.sort_by(f64::total_cmp);
    let mut angles: Vec<f64> = Vec::new();
    for a in all {
        if angles.iter().all(|&b| angle_dist(a, b) > SAME_ANGLE) {
            angles.push(a);
        }
    }
    let first = rings[0].angle(rings[0].pieces[0].at(0.0), x0);
    for r in rings.iter_mut() {
        r.split_at(&angles, x0)?;
        if r.pieces.len() != angles.len() {
            return Err(Error::Numerical(
                "loft sections did not split into matching edges".into(),
            ));
        }
        let at = r
            .starts()
            .iter()
            .position(|&p| angle_dist(r.angle(p, x0), first) <= SAME_ANGLE)
            .ok_or_else(|| Error::Numerical("loft sections lost a matching vertex".into()))?;
        r.pieces.rotate_left(at);
    }
    Ok(())
}

/// The normalized section parameters and total chord length over every control point.
fn chord_params(columns: &[Vec<Rail>], n: usize) -> (Vec<f64>, f64) {
    let mut acc = vec![0.0; n];
    for s in 1..n {
        let d: f64 = columns
            .iter()
            .map(|col| {
                col[s]
                    .pw
                    .iter()
                    .zip(&col[s - 1].pw)
                    .map(|(&a, &b)| point(a).dist(point(b)))
                    .sum::<f64>()
            })
            .sum();
        acc[s] = acc[s - 1] + d;
    }
    let total = acc[n - 1];
    let params = if total > 0.0 {
        acc.iter().map(|a| a / total).collect()
    } else {
        (0..n).map(|s| s as f64 / (n - 1) as f64).collect()
    };
    (params, total)
}

/// How the control points run across the sections of a smooth loft, at `params` from 0 to 1: the
/// lowest-degree Bézier that passes within the linear tolerance of every section, or a cubic
/// through them all.
fn across(columns: &[Vec<Rail>], params: &[f64]) -> Result<Across> {
    let n = params.len();
    if n == 2 {
        return rail::bezier_fit(params, 1);
    }
    for p in 2..=MAX_ACROSS_DEGREE.min(n - 1) {
        let fit = rail::bezier_fit(params, p)?;
        let mut worst: f64 = 0.0;
        for col in columns {
            for m in 0..col[0].pw.len() {
                let data: Vec<Hom> = col.iter().map(|r| r.pw[m]).collect();
                let ctrl = fit.apply(&data);
                for (s, &v) in params.iter().enumerate() {
                    worst = worst.max(point(fit.eval(&ctrl, v)).dist(point(data[s])));
                }
            }
        }
        if worst <= tol::LINEAR {
            return Ok(fit);
        }
    }
    rail::interpolation(params)
}

/// Lofts through `sections` in order, ruled (straight between consecutive sections) or smooth. The
/// first section's outline is the `start` face and the last one's the `end` face. Every face
/// between is `side`, and also carries the name of the first section's edge it grows from; where
/// sections with different edge counts split that edge, each part carries its name. Every section
/// has as many holes, and each hole is lofted with the one at its place in the next section.
pub fn loft(sections: &[Section], ruled: bool, feature: &str) -> Result<Brep> {
    lofted(sections, None, ruled, &LoftOptions::default(), feature)
}

/// Lofts through `sections` in order and on to the point `apex`, which lies beyond the last
/// section, ruled or smooth as [`loft`] does. Every side face meets the apex in a point: a flat
/// face there is a triangle, and a curved one has a pole. The sections have no holes; the first
/// one's outline is the `start` face, and there is no `end` face.
pub fn loft_to_point(
    sections: &[Section],
    apex: Point3,
    ruled: bool,
    feature: &str,
) -> Result<Brep> {
    lofted(
        sections,
        Some(apex),
        ruled,
        &LoftOptions::default(),
        feature,
    )
}

/// [`loft`], or [`loft_to_point`] with an `apex`, with optional end conditions, connections,
/// guides and a path.
///
/// With a [`Normal`](EndCondition::Normal) or [`Natural`](EndCondition::Natural) end,
/// the loft is smooth even through two sections.
/// Each unguided control column is fitted in homogeneous coordinates by a cubic spline through all
/// sections, with a knot at each section and a natural end at any free end. The derivative scale
/// is measured before the fit or further refinement of the matched columns.
///
/// Explicit [parameters](LoftOptions::parameters) replace the default spacing, not the choice
/// of fit. Invalid spacing or parameters on a ruled or path loft give [`Error::InvalidInput`].
///
/// [Guides](loft_guided) keep their own end tangents. A guide on a ruled loft, or one whose
/// tangent disagrees with a normal end, gives [`Error::InvalidInput`]. Connections take
/// precedence over guides when matching sections.
///
/// Along a [`path`](LoftOptions::path), the first section sits at the range's start, the last at
/// its end, and each other one where the path first crosses its plane after the section before.
/// The path carries its rotation-minimizing frame from the first section's axes, and each section
/// is read in the frame at its place, so one off the path keeps its offset. The readings run
/// across the sections by arc length along the path, and the frame carries them back out.
///
/// Returns [`Error::InvalidInput`] for a condition on a ruled loft or at the apex, if the
/// magnitude is not finite and positive, for a connection that does not take one point on each
/// section's outline or that crosses another between sections, or for a path whose range does not
/// increase, does not cross a section's plane after the section before, or runs in a section's
/// plane at its place. Returns [`Error::Unsupported`] for connections between sections with holes
/// or stretches with unequal edge counts, or for a path with an apex, an end condition,
/// connections or guides.
pub fn loft_with(
    sections: &[Section],
    apex: Option<Point3>,
    ruled: bool,
    options: &LoftOptions,
    feature: &str,
) -> Result<Brep> {
    let ends = [&options.start, &options.end];
    if options.parameters.is_some() && (ruled || options.path.is_some()) {
        return invalid("a ruled loft or a loft along a path takes no section parameters");
    }
    if ruled && !options.guides.is_empty() {
        return invalid("a ruled loft takes no guides");
    }
    if let Some((curve, range)) = &options.path {
        if apex.is_some()
            || ends.iter().any(|&e| *e != EndCondition::Free)
            || !options.connections.is_empty()
            || !options.guides.is_empty()
        {
            return Err(Error::Unsupported(
                "a loft along a path with an apex, an end condition, connections or guides".into(),
            ));
        }
        return path::lofted(sections, ruled, curve, *range, feature);
    }
    if ruled && ends.iter().any(|&e| *e != EndCondition::Free) {
        return invalid("a ruled loft takes no end condition");
    }
    if apex.is_some() && options.end != EndCondition::Free {
        return invalid("a loft to a point takes no end condition at the point");
    }
    for end in ends {
        if let EndCondition::Normal { magnitude } = *end
            && !(magnitude.is_finite() && magnitude > 0.0)
        {
            return invalid("an end condition's magnitude must be finite and positive");
        }
    }
    if options
        .connections
        .iter()
        .any(|points| points.len() != sections.len())
    {
        return invalid("a loft connection takes one point on each section");
    }
    if !options.connections.is_empty() && sections.iter().any(|s| s.profile.loops.len() > 1) {
        return Err(Error::Unsupported(
            "a loft with connections between sections with holes".into(),
        ));
    }
    lofted(sections, apex, ruled, options, feature)
}

/// The holes of each section after the first put in the order of the holes they loft from in the
/// section before: each hole where it lies from its outline's centroid, in space, and the holes
/// paired so that the sum of the distances between paired places is least, by the assignment
/// method of H. W. Kuhn ("The Hungarian method for the assignment problem", Naval Research
/// Logistics Quarterly 2, 1955, pp. 83–97). Holes listed in the same order stay in it unless
/// another pairing is shorter by more than the tolerance, so a symmetric section keeps its order.
fn match_holes(sections: &[Section], profiles: &mut [Profile]) {
    if profiles[0].loops.len() < 3 {
        return;
    }
    let places = |s: &Section, p: &Profile| -> Vec<Point3> {
        let o = centroid(&p.loops[0]);
        let o = s.frame.at(o.x, o.y);
        p.loops[1..]
            .iter()
            .map(|l| {
                let c = centroid(l);
                Point3::ZERO + (s.frame.at(c.x, c.y) - o)
            })
            .collect()
    };
    for i in 1..profiles.len() {
        let prev = places(&sections[i - 1], &profiles[i - 1]);
        let cur = places(&sections[i], &profiles[i]);
        let cost: Vec<Vec<f64>> = prev
            .iter()
            .map(|p| cur.iter().map(|c| p.dist(*c)).collect())
            .collect();
        let pairs = assignment(&cost);
        let total = |to: &[usize]| -> f64 { to.iter().enumerate().map(|(r, &c)| cost[r][c]).sum() };
        let kept: Vec<usize> = (0..prev.len()).collect();
        if total(&kept) <= total(&pairs) + prev.len() as f64 * tol::LINEAR {
            continue;
        }
        let holes = profiles[i].loops.split_off(1);
        profiles[i]
            .loops
            .extend(pairs.iter().map(|&c| holes[c].clone()));
    }
}

/// The column each row of the square `cost` is paired with so that the sum of the paired costs is
/// least: Kuhn's assignment method, in its O(n³) form with potentials on rows and columns.
fn assignment(cost: &[Vec<f64>]) -> Vec<usize> {
    let n = cost.len();
    // Rows and columns from 1; column 0 is where each row's search starts.
    let (mut u, mut v) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    let mut row_of = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];
    for r in 1..=n {
        row_of[0] = r;
        let mut col = 0;
        let mut least = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[col] = true;
            let row = row_of[col];
            let (mut delta, mut next) = (f64::INFINITY, 0);
            for c in 1..=n {
                if used[c] {
                    continue;
                }
                let reduced = cost[row - 1][c - 1] - u[row] - v[c];
                if reduced < least[c] {
                    least[c] = reduced;
                    way[c] = col;
                }
                if least[c] < delta {
                    delta = least[c];
                    next = c;
                }
            }
            for c in 0..=n {
                if used[c] {
                    u[row_of[c]] += delta;
                    v[c] -= delta;
                } else {
                    least[c] -= delta;
                }
            }
            col = next;
            if row_of[col] == 0 {
                break;
            }
        }
        while col != 0 {
            let prev = way[col];
            row_of[col] = row_of[prev];
            col = prev;
        }
    }
    let mut out = vec![0; n];
    for c in 1..=n {
        out[row_of[c] - 1] = c - 1;
    }
    out
}

/// The profiles of `sections`, normalized, each with as many loops; and the direction from the
/// first section's centre to the last's, or to `apex`, checked against the sections' planes.
fn prepare(sections: &[Section], apex: Option<Point3>) -> Result<(Vec<Profile>, Vec3)> {
    let n = sections.len();
    if n == 0 || n + usize::from(apex.is_some()) < 2 {
        return invalid("a loft needs at least two sections, or a section and an apex");
    }
    let mut profiles: Vec<Profile> = sections
        .iter()
        .map(|s| s.profile.normalized_apart())
        .collect::<Result<_>>()?;
    let loops = profiles[0].loops.len();
    if profiles.iter().any(|p| p.loops.len() != loops) {
        return invalid("a loft's sections must all have as many holes");
    }
    match_holes(sections, &mut profiles);
    if apex.is_some() && loops > 1 {
        return invalid("a loft to a point takes sections without holes");
    }
    let centers: Vec<Point3> = sections
        .iter()
        .zip(&profiles)
        .map(|(s, p)| {
            let c = centroid(&p.loops[0]);
            s.frame.at(c.x, c.y)
        })
        .collect();
    let far = apex.unwrap_or(centers[n - 1]);
    let Some(along) = (far - centers[0]).unit() else {
        return invalid("a loft's first and last sections share a centre");
    };
    if sections
        .iter()
        .any(|s| s.frame.z.dot(along).abs() <= tol::ANGULAR)
    {
        return invalid("a loft section's plane contains the loft direction");
    }
    // Sections on parallel planes must come in order across them: one that steps back, or sits on
    // its neighbour's plane, folds the sides over and covers part of the solid twice. An apex
    // comes after the last.
    let normal = sections[0].frame.z;
    if sections
        .iter()
        .all(|s| s.frame.z.cross(normal).norm() <= tol::ANGULAR)
    {
        let mut offsets: Vec<f64> = sections
            .iter()
            .map(|s| (s.frame.origin - sections[0].frame.origin).dot(normal))
            .collect();
        offsets.extend(apex.map(|a| (a - sections[0].frame.origin).dot(normal)));
        let rises = offsets.windows(2).all(|w| w[1] - w[0] > tol::LINEAR);
        let falls = offsets.windows(2).all(|w| w[0] - w[1] > tol::LINEAR);
        if !rises && !falls {
            return invalid("a loft's parallel sections do not come in order across their planes");
        }
    }
    Ok((profiles, along))
}

/// Each column's rails down its rows, at one degree on one knot vector.
fn columns_of(pieces: &[Vec<Piece>]) -> Result<Vec<Vec<Rail>>> {
    let k = pieces[0].len();
    (0..k)
        .map(|j| {
            let mut col: Vec<Rail> = pieces
                .iter()
                .map(|row| {
                    let p = &row[j];
                    Rail::of_curve(&p.curve, p.t0, p.t1)
                })
                .collect::<Result<_>>()?;
            rail::make_compatible(&mut col);
            Ok(col)
        })
        .collect()
}

/// The ruled bands between consecutive rows: a side that joins straight pieces (or a point and a
/// straight piece) in one plane is that plane.
fn ruled_bands(pieces: &[Vec<Piece>], columns: &[Vec<Rail>]) -> Result<Vec<Band>> {
    let lin = rail::bezier_fit(&[0.0, 1.0], 1)?;
    let k = columns.len();
    (0..pieces.len() - 1)
        .map(|lo| {
            let hi = lo + 1;
            let sides = (0..k)
                .map(|j| Rail {
                    degree: 1,
                    knots: vec![0.0, 0.0, 1.0, 1.0],
                    pw: vec![columns[j][lo].pw[0], columns[j][hi].pw[0]],
                })
                .collect();
            let surfaces = (0..k)
                .map(|j| {
                    let (pl, ph) = (&pieces[lo][j], &pieces[hi][j]);
                    let (rl, rh) = (&columns[j][lo], &columns[j][hi]);
                    let flat = (pl.straight || pl.point)
                        && (ph.straight || ph.point)
                        && skin::flat_side([rl.start(), rl.end()], [rh.start(), rh.end()])
                            .is_some();
                    if flat {
                        Ok(None)
                    } else {
                        skin(&columns[j], &[lo, hi], &lin).map(Some)
                    }
                })
                .collect::<Result<_>>()?;
            Ok(Band {
                lo,
                hi,
                sides,
                surfaces,
            })
        })
        .collect()
}

/// One smooth band through every row using the given fit across the sections.
fn smooth_band(columns: &[Vec<Rail>], rows: usize, acr: &Across) -> Result<Band> {
    let picked: Vec<usize> = (0..rows).collect();
    let sides = columns
        .iter()
        .map(|col| {
            let data: Vec<Hom> = col.iter().map(|r| r.pw[0]).collect();
            Rail {
                degree: acr.degree,
                knots: acr.knots.clone(),
                pw: acr.apply(&data),
            }
        })
        .collect();
    let surfaces = columns
        .iter()
        .map(|col| skin(col, &picked, acr).map(Some))
        .collect::<Result<_>>()?;
    Ok(Band {
        lo: 0,
        hi: rows - 1,
        sides,
        surfaces,
    })
}

/// The `start` face on `first`'s edges and the `end` face on `last`'s (none where the loft ends in
/// a point), one loop for each of the loft's loops, and the solid they close with `faces`.
fn close(
    mut b: Brep,
    mut faces: Vec<FaceId>,
    frames: [Frame; 2],
    first: &[Vec<CapEdge>],
    last: &[Vec<CapEdge>],
    feature: &str,
) -> Result<Brep> {
    for (loops, fr, name, reversed) in [
        (first, frames[0], FaceName::START, true),
        (last, frames[1], FaceName::END, false),
    ] {
        if loops.iter().all(|l| l.is_empty()) {
            continue;
        }
        let face = b.add_face(
            Surface::Plane(Plane { frame: fr }),
            reversed,
            [FaceName::new(feature, name)],
        );
        for edges in loops {
            let lp: Vec<CoedgeSpec> = if reversed {
                edges
                    .iter()
                    .rev()
                    .map(|e| coedge(e.id, true, skin::projected(&fr, e.end)))
                    .collect()
            } else {
                edges
                    .iter()
                    .map(|e| coedge(e.id, false, skin::projected(&fr, e.start)))
                    .collect()
            };
            b.add_loop(face, lp);
        }
        faces.push(face);
    }
    let shell = b.add_shell(faces);
    b.add_solid(vec![shell]);
    let issues = check::check(&b);
    if issues.is_empty() {
        Ok(b)
    } else {
        Err(Error::InvalidResult(
            issues.into_iter().map(|i| i.to_string()).collect(),
        ))
    }
}

fn coedge(edge: EdgeId, reversed: bool, pcurve: PCurve) -> CoedgeSpec {
    CoedgeSpec {
        edge,
        reversed,
        pcurve,
    }
}

fn lofted(
    sections: &[Section],
    apex: Option<Point3>,
    ruled: bool,
    options: &LoftOptions,
    feature: &str,
) -> Result<Brep> {
    let (profiles, along) = prepare(sections, apex)?;
    let spacing = if let Some(values) = &options.parameters {
        let count = sections.len() + usize::from(apex.is_some());
        if values.len() != count {
            return invalid("a loft takes one parameter per section including the apex");
        }
        let span = values[count - 1] - values[0];
        let ts: Vec<_> = values.iter().map(|t| (t - values[0]) / span).collect();
        if span <= 0.0 || !ts.iter().all(|t| t.is_finite()) || !ts.windows(2).all(|w| w[0] < w[1]) {
            return invalid("loft parameters must be finite and strictly increasing");
        }
        Some(ts)
    } else {
        None
    };
    let connected = !options.connections.is_empty();
    let ends = [&options.start, &options.end];
    let conditioned = ends.iter().any(|&e| *e != EndCondition::Free);
    let (mut length, mut points) = (0.0, 0);
    let mut frames = None;
    let mut matched = Vec::new();
    let mut remaining: Vec<_> = options.guides.iter().collect();
    for li in 0..profiles[0].loops.len() {
        let mut rings: Vec<Ring> = sections
            .iter()
            .zip(&profiles)
            .map(|(s, p)| ring(s, &p.loops[li], along))
            .collect::<Result<_>>()?;
        let guides = guide::split(&mut rings, sections, apex, &mut remaining)?;
        let connections = if connected {
            connect_rings(&mut rings, &options.connections)?
        } else {
            if let Some(first) = guides.first() {
                guide::align(&mut rings, first)?;
            } else {
                match_rings(&mut rings)?;
            }
            Vec::new()
        };
        if frames.is_none() {
            frames = Some([rings[0].frame, rings[rings.len() - 1].frame]);
        }
        let mut pieces: Vec<Vec<Piece>> = rings.into_iter().map(|r| r.pieces).collect();
        if let Some(a) = apex {
            pieces.push(vec![Piece::point(a); pieces[0].len()]);
        }
        let columns = columns_of(&pieces)?;
        let params = conditioned.then(|| {
            let (params, total) = chord_params(&columns, pieces.len());
            length += total;
            points += columns.iter().map(|col| col[0].pw.len()).sum::<usize>();
            params
        });
        matched.push((pieces, columns, params, connections, guides));
    }
    if !remaining.is_empty() {
        return invalid("a loft's guide misses its first section");
    }
    let frames =
        frames.ok_or_else(|| Error::InvalidInput("a loft section has no outline".into()))?;
    let given = std::array::from_fn(|i| match *ends[i] {
        EndCondition::Free | EndCondition::Natural => None,
        EndCondition::Normal { magnitude } => {
            Some(frames[i].z * (magnitude * (length / points as f64)))
        }
    });
    let mut b = Brep::new();
    let mut faces = Vec::new();
    let (mut first, mut last) = (Vec::new(), Vec::new());
    for (pieces, columns, params, connections, guides) in matched {
        let rows = pieces.len();
        let bands = if !guides.is_empty() {
            vec![guide::band(
                &columns,
                &guides,
                conditioned.then_some(given),
                spacing.as_deref(),
            )?]
        } else if let Some(params) = params {
            vec![smooth_band(
                &columns,
                rows,
                &rail::clamped(spacing.as_deref().unwrap_or(&params), given)?,
            )?]
        } else if ruled || rows == 2 {
            ruled_bands(&pieces, &columns)?
        } else {
            let defaults;
            let params = match &spacing {
                Some(ts) => ts,
                None => {
                    defaults = chord_params(&columns, rows).0;
                    &defaults
                }
            };
            vec![smooth_band(&columns, rows, &across(&columns, params)?)?]
        };
        let names: Vec<Names> = pieces[0].iter().map(|p| p.names.clone()).collect();
        if !connections.is_empty() {
            let whole_conics = columns.len() == 1
                && pieces.iter().all(|row| {
                    row[0].point || matches!(row[0].curve, Curve::Circle(_) | Curve::Ellipse(_))
                });
            for band in &bands {
                let band_apex = apex.filter(|_| band.hi == sections.len());
                check_connections(band, &connections, band_apex)?;
                if whole_conics && let [Some(Surface::Nurbs(surface))] = band.surfaces.as_slice() {
                    check_conic_band(surface, band_apex)?;
                }
            }
        }
        let s = skin::add_sides(&mut b, &pieces, &columns, &bands, &names, feature)?;
        faces.extend(s.faces);
        first.push(s.first);
        last.push(s.last);
    }
    close(b, faces, frames, &first, &last, feature)
}

/// Check the actual side curves, since equal connection indices can still make them cross.
fn check_connections(band: &Band, connections: &[usize], apex: Option<Point3>) -> Result<()> {
    if connections.len() < 2 {
        return Ok(());
    }
    let mut rails = Vec::with_capacity(connections.len());
    for &column in connections {
        let rail = &band.sides[column];
        let (curve, end) = if rail.degree == 1 && rail.pw.len() == 2 {
            let (line, len) = Line::through(rail.start(), rail.end())
                .ok_or_else(|| Error::InvalidInput("a loft has an edge of zero length".into()))?;
            (Curve::Line(line), len)
        } else {
            (Curve::Nurbs(Box::new(skin::nurbs_curve(rail)?)), 1.0)
        };
        rails.push((curve, end));
    }
    for (i, (a, end_a)) in rails.iter().enumerate() {
        for (b, end_b) in &rails[..i] {
            if curve_curve(a, (0.0, *end_a), b, (0.0, *end_b))
                .iter()
                .any(|p| apex.is_none_or(|a| a.dist(*p) > tol::LINEAR))
            {
                return invalid("a loft's connections make its sides cross between sections");
            }
        }
    }
    Ok(())
}

/// A whole conic loses its interior where the two conjugate diameters become collinear.
fn check_conic_band(surface: &NurbsSurface, apex: Option<Point3>) -> Result<()> {
    let diameters = |v| {
        let at = |u| surface.eval(u, v);
        [at(0.0) - at(0.5), at(0.25) - at(0.75)]
    };
    let rails: Vec<_> = [0.0, 0.25, 0.5, 0.75]
        .into_iter()
        .map(|u| {
            let curve = Curve::Nurbs(Box::new(surface.iso_curve(true, u)));
            let rail = Rail::of_curve(&curve, 0.0, 1.0)?;
            Ok(rail.refined(&rail.breaks()))
        })
        .collect::<Result<_>>()?;
    let n = rails[0].degree;
    let mut knots = vec![0.0];
    knots.extend(rails[0].breaks());
    knots.push(1.0);
    let xyz = |r: usize, i: usize| {
        let [x, y, z, _] = rails[r].pw[i];
        Vec3::new(x, y, z)
    };
    for (span, w) in knots.windows(2).enumerate() {
        let [a, b] = diameters(w[0]);
        let normal = a.cross(b);
        // The four quarter points have equal positive weights. The cross product of the
        // homogeneous diameter numerators therefore has the same zeros as the true one.
        let mut area = vec![0.0; 2 * n + 1];
        let offset = span * n;
        for i in 0..=n {
            let a = xyz(0, offset + i) - xyz(2, offset + i);
            for j in 0..=n {
                let b = xyz(1, offset + j) - xyz(3, offset + j);
                area[i + j] += a.cross(b).dot(normal) * binomial(n, i) * binomial(n, j)
                    / binomial(2 * n, i + j);
            }
        }
        let derivative: Vec<_> = area.windows(2).map(|c| c[1] - c[0]).collect();
        let mut candidates = vec![w[0], w[1]];
        // The extrema include tangent roots, which do not change the sign of the area.
        bernstein_roots(&area, w[0], w[1], 32, &mut candidates);
        bernstein_roots(&derivative, w[0], w[1], 32, &mut candidates);
        for v in candidates {
            let [a, b] = diameters(v);
            let width = a.norm().max(b.norm()).max(tol::LINEAR);
            if v > 0.0
                && v < 1.0
                && a.cross(b).norm() <= tol::LINEAR * width
                && apex.is_none_or(|p| surface.eval(0.0, v).dist(p) > tol::LINEAR)
            {
                return invalid("a loft's connections collapse a conic between sections");
            }
        }
    }
    Ok(())
}

fn split_hom(pw: &[Hom]) -> (Vec<Point3>, Option<Vec<f64>>) {
    let pts = pw.iter().map(|&h| point(h)).collect();
    let w: Vec<f64> = pw.iter().map(|h| h[3]).collect();
    let rational = w.iter().any(|&x| (x - 1.0).abs() > 1e-15);
    (pts, rational.then_some(w))
}

/// How far a loft face's surface runs on past each of its edges, as a fraction of its parameter
/// range. Intersections that end on an edge are then traced and fitted across it, as on a swept
/// surface, rather than stopping where the surface does.
const RUN_ON: f64 = 0.1;

/// The surface through one column's rails at the `picked` sections, `u` along the rails and `v`
/// across the sections, carried on past every edge that is not a seam.
fn skin(col: &[Rail], picked: &[usize], acr: &Across) -> Result<Surface> {
    let closed = col[0].start().dist(col[0].end()) <= tol::LINEAR;
    let rails: Vec<(Vec<f64>, Vec<Hom>)> = picked
        .iter()
        .map(|&s| {
            let r = &col[s];
            if closed {
                (r.knots.clone(), r.pw.clone())
            } else {
                rail::extended(r.degree, &r.knots, &r.pw, RUN_ON)
            }
        })
        .collect();
    let ku = rails[0].0.clone();
    let nu = rails[0].1.len();
    let mut kv = Vec::new();
    let mut net: Vec<Hom> = Vec::new();
    for m in 0..nu {
        let data: Vec<Hom> = rails.iter().map(|r| r.1[m]).collect();
        let (k, ctrl) = rail::extended(acr.degree, &acr.knots, &acr.apply(&data), RUN_ON);
        kv = k;
        net.extend(ctrl);
    }
    let nv = net.len() / nu;
    if net.iter().any(|h| h[3].is_nan() || h[3] <= 0.0) {
        return Err(Error::Numerical(
            "a loft surface came out with a weight that is not positive".into(),
        ));
    }
    let (pts, w) = split_hom(&net);
    let s = NurbsSurface::new((col[0].degree, acr.degree), (ku, kv), (nu, nv), pts, w)?;
    Ok(Surface::Nurbs(Box::new(s)))
}

/// The surface of the net `net[m][i]`, `i` along `u` and `m` along `v`, carried on past its four
/// edges by [`RUN_ON`].
fn extended_surface(
    degrees: (usize, usize),
    knots: (&[f64], &[f64]),
    net: &[Vec<Hom>],
) -> Result<Surface> {
    let rows: Vec<(Vec<f64>, Vec<Hom>)> = net
        .iter()
        .map(|row| rail::extended(degrees.0, knots.0, row, RUN_ON))
        .collect();
    let ku = rows[0].0.clone();
    let nu = rows[0].1.len();
    let mut kv = Vec::new();
    let mut pw: Vec<Hom> = Vec::new();
    for i in 0..nu {
        let data: Vec<Hom> = rows.iter().map(|r| r.1[i]).collect();
        let (k, ctrl) = rail::extended(degrees.1, knots.1, &data, RUN_ON);
        kv = k;
        pw.extend(ctrl);
    }
    let nv = pw.len() / nu;
    let (pts, w) = split_hom(&pw);
    let s = NurbsSurface::new(degrees, (ku, kv), (nu, nv), pts, w)?;
    Ok(Surface::Nurbs(Box::new(s)))
}
