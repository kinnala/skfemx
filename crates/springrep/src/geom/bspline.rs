//! Non-rational B-spline curves, and cubic interpolation through point lists.

use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicUsize, Ordering},
};

use crate::{
    Result,
    error::invalid,
    math::{Aabb, Transform, Vec3},
    numeric::{SparseRow, solve_banded, solve_cyclic},
    tol,
};

/// The highest degree a B-spline may have; the kernel interpolates with cubics.
pub(super) const MAX_DEGREE: usize = 3;
const W: usize = MAX_DEGREE + 1;

/// A non-rational B-spline. A periodic one stores its first `degree` control points again at the
/// end and its knot vector unwrapped past both ends, so evaluation is the open algorithm on the
/// wrapped parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct BSpline {
    degree: usize,
    knots: Vec<f64>,
    ctrl: Vec<Vec3>,
    periodic: bool,
    spans: SpanCache,
    polys: PolyCache,
    last_span: SpanHint,
}

/// Each knot span's parameter range and a ball holding its control points, so the span (inside
/// their convex hull) lies in the ball.
#[derive(Debug)]
struct Span {
    t0: f64,
    t1: f64,
    centre: Vec3,
    radius: f64,
}

/// Built on first use; it depends only on the spline, so it never takes part in equality.
#[derive(Clone, Debug, Default)]
struct SpanCache(OnceLock<Arc<Vec<Span>>>);

impl PartialEq for SpanCache {
    fn eq(&self, _: &SpanCache) -> bool {
        true
    }
}

/// Each nonempty span's curve as polynomials in the span's local parameter, about its start and
/// about its end, by span number: evaluating one is a Horner pass with no basis recurrence. Built
/// on first use; it depends only on the spline, so it never takes part in equality.
#[derive(Clone, Debug, Default)]
struct PolyCache(OnceLock<Arc<Vec<Option<SpanSeries>>>>);

/// One span's coefficients about its start and about its end, the powers past the degree zero.
type SpanSeries = [[Vec3; W]; 2];

impl PartialEq for PolyCache {
    fn eq(&self, _: &PolyCache) -> bool {
        true
    }
}

/// The span the last evaluation fell in, to try first: only a hint, so it never takes part in
/// equality, and a clone may start from its original's.
#[derive(Debug, Default)]
struct SpanHint(AtomicUsize);

impl Clone for SpanHint {
    fn clone(&self) -> SpanHint {
        SpanHint(AtomicUsize::new(self.0.load(Ordering::Relaxed)))
    }
}

impl PartialEq for SpanHint {
    fn eq(&self, _: &SpanHint) -> bool {
        true
    }
}

impl BSpline {
    /// An open spline from its parts. The knots must be nondecreasing and number
    /// `ctrl.len() + degree + 1`.
    pub fn new(degree: usize, knots: Vec<f64>, ctrl: Vec<Vec3>) -> Result<BSpline> {
        if degree == 0 || degree > MAX_DEGREE {
            return invalid("B-spline degree must be 1 to 3");
        }
        if ctrl.len() <= degree {
            return invalid("a B-spline needs more control points than its degree");
        }
        if knots.len() != ctrl.len() + degree + 1 {
            return invalid("B-spline knot count must be control points + degree + 1");
        }
        if knots.windows(2).any(|w| w[1] < w[0]) {
            return invalid("B-spline knots must not decrease");
        }
        let s = BSpline {
            degree,
            knots,
            ctrl,
            periodic: false,
            spans: SpanCache::default(),
            polys: PolyCache::default(),
            last_span: SpanHint::default(),
        };
        let (a, b) = s.domain();
        if b - a <= 0.0 {
            return invalid("B-spline has an empty domain");
        }
        Ok(s)
    }

    pub fn degree(&self) -> usize {
        self.degree
    }

    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    pub fn control_points(&self) -> &[Vec3] {
        &self.ctrl
    }

    pub fn is_periodic(&self) -> bool {
        self.periodic
    }

    pub fn domain(&self) -> (f64, f64) {
        (self.knots[self.degree], self.knots[self.ctrl.len()])
    }

    pub fn period(&self) -> Option<f64> {
        self.periodic.then(|| {
            let (a, b) = self.domain();
            b - a
        })
    }

    /// The distinct knots strictly inside (t0, t1), where the curve may lose smoothness.
    pub fn breakpoints(&self, t0: f64, t1: f64) -> Vec<f64> {
        let (a, b) = self.domain();
        let mut out = Vec::new();
        let mut push = |k: f64| {
            if k > t0 && k < t1 && out.last().is_none_or(|&l: &f64| k > l) {
                out.push(k);
            }
        };
        match self.period() {
            Some(p) => {
                let start = ((t0 - a) / p).floor() as i64;
                let end = ((t1 - a) / p).ceil() as i64;
                for w in start..=end {
                    for &k in &self.knots[self.degree..=self.ctrl.len()] {
                        push(k + w as f64 * p);
                    }
                }
            }
            None => {
                for &k in &self.knots {
                    if k > a && k < b {
                        push(k);
                    }
                }
            }
        }
        out
    }

    fn wrap(&self, t: f64) -> f64 {
        let (a, b) = self.domain();
        match self.period() {
            Some(p) => {
                let w = a + (t - a).rem_euclid(p);
                if w >= b { a } else { w }
            }
            None => t,
        }
    }

    fn span(&self, t: f64) -> usize {
        let (p, m) = (self.degree, self.ctrl.len());
        if t >= self.knots[m] {
            let mut i = m - 1;
            while i > p && self.knots[i] >= self.knots[m] {
                i -= 1;
            }
            return i;
        }
        if t <= self.knots[p] {
            let mut i = p;
            while i + 1 < m && self.knots[i + 1] <= self.knots[p] {
                i += 1;
            }
            return i;
        }
        // Here knots[p] < t < knots[m], and the span is the one `i` with knots[i] ≤ t <
        // knots[i + 1]: there is exactly one, the knots being in order. Evaluations come in runs
        // along a curve, so the span found last, or the one after it, is tried first; a span that
        // passes the test is that one, so the answer is the halving's from wherever it starts.
        let last = self.last_span.0.load(Ordering::Relaxed);
        for i in [last, last + 1] {
            if i >= p && i < m && self.knots[i] <= t && t < self.knots[i + 1] {
                if i != last {
                    self.last_span.0.store(i, Ordering::Relaxed);
                }
                return i;
            }
        }
        let (mut lo, mut hi) = (p, m);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if t < self.knots[mid] {
                hi = mid
            } else {
                lo = mid
            }
        }
        self.last_span.0.store(lo, Ordering::Relaxed);
        lo
    }

    /// Basis function values and derivatives up to `nd` at `t` in span `i`.
    fn basis_ders(&self, i: usize, t: f64, nd: usize) -> [[f64; W]; W] {
        super::nurbs::basis_derivatives(self.degree, &self.knots, i, t, nd)
    }

    /// The point and its first `nd` derivatives at `t`, from the span's polynomial about the
    /// nearer end of the span: exact at both ends, and its local parameter at most ½.
    pub fn eval_ders(&self, t: f64, nd: usize) -> [Vec3; 3] {
        let t = self.wrap(t);
        let i = self.span(t);
        let (t0, t1) = (self.knots[i], self.knots[i + 1]);
        let h = t1 - t0;
        let x = (t - t0) / h;
        let (s, end) = if x > 0.5 { (x - 1.0, 1) } else { (x, 0) };
        let c = &self.polys()[i]
            .as_ref()
            .expect("a span holds its parameter")[end];
        let p = self.degree;
        let (mut p0, mut p1, mut p2) = (c[p], Vec3::ZERO, Vec3::ZERO);
        for k in (0..p).rev() {
            if nd >= 2 {
                p2 = p2 * s + p1;
            }
            if nd >= 1 {
                p1 = p1 * s + p0;
            }
            p0 = p0 * s + c[k];
        }
        [p0, p1 / h, p2 * (2.0 / (h * h))]
    }

    fn polys(&self) -> &[Option<SpanSeries>] {
        self.polys.0.get_or_init(|| {
            let p = self.degree;
            let mut out = vec![None; self.ctrl.len()];
            for (i, o) in out.iter_mut().enumerate().skip(p) {
                if self.knots[i + 1] <= self.knots[i] {
                    continue;
                }
                *o = Some([false, true].map(|end| {
                    let basis = super::nurbs::span_series::<W>(p, &self.knots, i, end);
                    let mut c = [Vec3::ZERO; W];
                    for (k, ck) in c.iter_mut().enumerate().take(p + 1) {
                        *ck =
                            (0..=p).fold(Vec3::ZERO, |a, j| a + self.ctrl[i - p + j] * basis[j][k]);
                    }
                    c
                }));
            }
            Arc::new(out)
        })
    }

    /// [`BSpline::eval_ders`] by the basis recurrence, for checking the polynomials.
    #[cfg(test)]
    fn eval_ders_by_basis(&self, t: f64, nd: usize) -> [Vec3; 3] {
        let t = self.wrap(t);
        let i = self.span(t);
        let ders = self.basis_ders(i, t, nd);
        let mut out = [Vec3::ZERO; 3];
        for (k, row) in ders.iter().enumerate().take(nd.min(2) + 1) {
            let mut s = Vec3::ZERO;
            for (j, &n) in row.iter().enumerate().take(self.degree + 1) {
                s += self.ctrl[i - self.degree + j] * n;
            }
            out[k] = s;
        }
        out
    }

    pub fn eval(&self, t: f64) -> Vec3 {
        self.eval_ders(t, 0)[0]
    }

    pub fn transformed(&self, t: &Transform) -> BSpline {
        BSpline {
            ctrl: self.ctrl.iter().map(|&p| t.point(p)).collect(),
            spans: SpanCache::default(),
            polys: PolyCache::default(),
            last_span: SpanHint::default(),
            ..self.clone()
        }
    }

    fn spans(&self) -> &[Span] {
        self.spans.0.get_or_init(|| {
            let p = self.degree;
            let spans = (p..self.ctrl.len())
                .filter(|&i| self.knots[i + 1] > self.knots[i])
                .map(|i| {
                    let pts = &self.ctrl[i - p..=i];
                    let centre = pts.iter().fold(Vec3::ZERO, |a, &q| a + q) / pts.len() as f64;
                    let radius = pts.iter().map(|q| q.dist(centre)).fold(0.0, f64::max);
                    Span {
                        t0: self.knots[i],
                        t1: self.knots[i + 1],
                        centre,
                        radius: radius * (1.0 + 1e-12) + 1e-12,
                    }
                })
                .collect();
            Arc::new(spans)
        })
    }

    /// [t0, t1] cut where the polynomial pieces meet, each piece with its knot span, or `None`
    /// where an open spline's range runs past its ends and the end spans extend.
    fn pieces(&self, t0: f64, t1: f64) -> Vec<(f64, f64, Option<&Span>)> {
        let (a, b) = self.domain();
        let mut out = Vec::new();
        let shifts = match self.period() {
            Some(period) => {
                let k0 = ((t0 - b) / period).floor() as i64;
                let k1 = ((t1 - a) / period).ceil() as i64;
                (k0..=k1).map(|k| k as f64 * period).collect()
            }
            None => {
                if t0 < a {
                    out.push((t0, t1.min(a), None));
                }
                if t1 > b {
                    out.push((t0.max(b), t1, None));
                }
                vec![0.0]
            }
        };
        let spans = self.spans();
        for shift in shifts {
            let first = spans.partition_point(|s| s.t1 + shift < t0);
            for s in &spans[first..] {
                if s.t0 + shift > t1 {
                    break;
                }
                let (lo, hi) = ((s.t0 + shift).max(t0), (s.t1 + shift).min(t1));
                if lo <= hi {
                    out.push((lo, hi, Some(s)));
                }
            }
        }
        out
    }

    /// Parameters strictly inside (t0, t1) where the coordinate along `dir` is stationary: on each
    /// piece that coordinate's derivative is a polynomial of degree below three, solved exactly.
    pub fn extremes(&self, dir: Vec3, t0: f64, t1: f64) -> Vec<f64> {
        self.extremes_along(&[dir], t0, t1, |_| false)
            .swap_remove(0)
    }

    /// The tight box of the curve over [t0, t1]: its ends and every coordinate's extremes.
    pub fn bbox(&self, t0: f64, t1: f64) -> Aabb {
        let mut bb = Aabb::EMPTY;
        bb.add(self.eval(t0));
        bb.add(self.eval(t1));
        // A piece whose control points' ball lies in the ends' box cannot widen it.
        let ends = bb;
        let inside = |s: &Span| {
            (0..3).all(|k| {
                s.centre[k] - s.radius >= ends.min[k] && s.centre[k] + s.radius <= ends.max[k]
            })
        };
        for ts in self.extremes_along(&[Vec3::X, Vec3::Y, Vec3::Z], t0, t1, inside) {
            for t in ts {
                bb.add(self.eval(t));
            }
        }
        bb
    }

    /// [`BSpline::extremes`] along each of `dirs`, sharing the derivative evaluations, on the
    /// pieces whose control points are not all `inside`.
    fn extremes_along(
        &self,
        dirs: &[Vec3],
        t0: f64,
        t1: f64,
        inside: impl Fn(&Span) -> bool,
    ) -> Vec<Vec<f64>> {
        let mut outs = vec![Vec::new(); dirs.len()];
        let der = |t: f64| self.eval_ders(t, 1)[1];
        let mut last: Option<(f64, Vec3)> = None;
        for (lo, hi, span) in self.pieces(t0, t1) {
            if hi <= lo || span.is_some_and(&inside) {
                continue;
            }
            let d_lo = match last {
                Some((t, d)) if t == lo => d,
                _ => der(lo),
            };
            let (d_mid, d_hi) = (der(0.5 * (lo + hi)), der(hi));
            last = Some((hi, d_hi));
            for (dir, out) in dirs.iter().zip(&mut outs) {
                let (g0, g1, g2) = (d_lo.dot(*dir), d_mid.dot(*dir), d_hi.dot(*dir));
                extremes_on_piece(out, (g0, g1, g2), lo, hi, t0, t1);
            }
        }
        for out in &mut outs {
            out.sort_by(f64::total_cmp);
        }
        outs
    }

    /// The parameter in [t0, t1] of the point nearest `p`, measuring distance across `along`
    /// (a unit vector) when it is given, as an extrusion along it sees the curve. Only the spans
    /// whose ball could hold a nearer point than the best so far are searched.
    pub fn nearest(&self, p: Vec3, along: Option<Vec3>, t0: f64, t1: f64) -> f64 {
        let flat = |v: Vec3| match along {
            Some(d) => v - d * v.dot(d),
            None => v,
        };
        let pieces: Vec<(f64, f64, f64)> = self
            .pieces(t0, t1)
            .into_iter()
            .map(|(lo, hi, span)| {
                let gap = span.map_or(0.0, |s| (flat(s.centre - p).norm() - s.radius).max(0.0));
                (gap, lo, hi)
            })
            .collect();
        let dist = |t: f64| flat(self.eval(t) - p).norm();
        let search = |lo: f64, hi: f64| {
            let n = 8;
            let mut seed = (f64::INFINITY, lo);
            for i in 0..=n {
                let t = lo + (hi - lo) * i as f64 / n as f64;
                let d = dist(t);
                if d < seed.0 {
                    seed = (d, t);
                }
            }
            let mut t = seed.1;
            for _ in 0..50 {
                let [c, d1, d2] = self.eval_ders(t, 2);
                let (r, d1, d2) = (flat(c - p), flat(d1), flat(d2));
                let f = r.dot(d1);
                let df = d1.norm2() + r.dot(d2);
                if df.abs() < 1e-300 {
                    break;
                }
                let next = (t - f / df.max(d1.norm2() * 0.1)).clamp(lo, hi);
                let done = (next - t).abs() <= 1e-15 * (1.0 + t.abs());
                t = next;
                if done {
                    break;
                }
            }
            let d = dist(t);
            if d <= seed.0 { (d, t) } else { seed }
        };
        // The search stops at the first piece whose gap passes the best distance, and the piece of
        // least gap comes first, so no piece whose gap passes that piece's distance is reached.
        let Some(first) = (0..pieces.len()).min_by(|&a, &b| pieces[a].0.total_cmp(&pieces[b].0))
        else {
            return t0;
        };
        let bound = search(pieces[first].1, pieces[first].2).0;
        let mut order: Vec<(f64, f64, f64)> = pieces.into_iter().filter(|q| q.0 <= bound).collect();
        order.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut best = (f64::INFINITY, t0);
        for (gap, lo, hi) in order {
            if gap > best.0 {
                break;
            }
            let found = search(lo, hi);
            if found.0 < best.0 {
                best = found;
            }
        }
        best.1
    }

    /// The basis function values of every control point at `t`, for collocation.
    fn basis_row(&self, t: f64) -> (usize, Vec<f64>) {
        let i = self.span(t);
        (
            i - self.degree,
            self.basis_ders(i, t, 0)[0][..=self.degree].to_vec(),
        )
    }

    /// The open spline through `points` in order, at chord-length parameters. Four or more points
    /// give a cubic with not-a-knot ends; three a quadratic; two a line.
    pub fn interpolate(points: &[Vec3]) -> Result<BSpline> {
        let n = points.len();
        if n < 2 {
            return invalid("interpolation needs at least two points");
        }
        let params = chord_params(points, false)?;
        BSpline::interpolate_at(points, &params)
    }

    /// The open spline through `points` at the increasing parameters `params`: a cubic with
    /// not-a-knot ends from four points, a quadratic through three, a line through two.
    pub fn interpolate_at(points: &[Vec3], params: &[f64]) -> Result<BSpline> {
        let n = points.len();
        if n < 2 || params.len() != n {
            return invalid("interpolation needs a parameter for each of at least two points");
        }
        let p = (n - 1).min(3);
        let mut knots = vec![params[0]; p + 1];
        if p == 3 {
            knots.extend_from_slice(&params[2..n - 2]);
        }
        knots.extend(std::iter::repeat_n(params[n - 1], p + 1));
        let shape = BSpline {
            degree: p,
            knots,
            ctrl: vec![Vec3::ZERO; n],
            periodic: false,
            spans: SpanCache::default(),
            polys: PolyCache::default(),
            last_span: SpanHint::default(),
        };
        let rows = params.iter().map(|&t| shape.basis_row(t)).collect();
        let b: Vec<f64> = points.iter().flat_map(|p| p.to_array()).collect();
        let x = solve_banded(rows, b, 3)?;
        let ctrl = x.chunks(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
        BSpline::new(p, shape.knots, ctrl)
    }

    /// [`BSpline::interpolate_at`], a cubic with the same knots, its derivative at either end the
    /// one `ends` gives there, held in place of the point next to that end: the curve passes
    /// through every point but those, which it comes as near as a cubic over the two spans at
    /// the end comes to a curve through them. The knots are those of the not-a-knot interpolant,
    /// which meets the Schoenberg–Whitney conditions with a derivative at the end in place of the
    /// point next to it, both lying in the first span (C. de Boor, *A Practical Guide to
    /// Splines*, rev. ed., Springer, 2001). Fewer than six points, or no derivative, give
    /// [`BSpline::interpolate_at`].
    pub(crate) fn interpolate_ends_held(
        points: &[Vec3],
        params: &[f64],
        ends: [Option<Vec3>; 2],
    ) -> Result<BSpline> {
        let n = points.len();
        if params.len() != n || n < 6 || ends == [None, None] {
            return BSpline::interpolate_at(points, params);
        }
        let mut knots = vec![params[0]; 4];
        knots.extend_from_slice(&params[2..n - 2]);
        knots.extend([params[n - 1]; 4]);
        let shape = BSpline {
            degree: 3,
            knots,
            ctrl: vec![Vec3::ZERO; n],
            periodic: false,
            spans: SpanCache::default(),
            polys: PolyCache::default(),
            last_span: SpanHint::default(),
        };
        let mut rows: Vec<SparseRow> = params.iter().map(|&t| shape.basis_row(t)).collect();
        let mut b: Vec<Vec3> = points.to_vec();
        for (k, (at, end)) in [(1, 0), (n - 2, n - 1)].into_iter().enumerate() {
            if let Some(d) = ends[k] {
                let t = params[end];
                let i = shape.span(t);
                rows[at] = (i - 3, shape.basis_ders(i, t, 1)[1][..=3].to_vec());
                b[at] = d;
            }
        }
        let b: Vec<f64> = b.iter().flat_map(|p| p.to_array()).collect();
        let x = solve_banded(rows, b, 3)?;
        let ctrl = x.chunks(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
        BSpline::new(3, shape.knots, ctrl)
    }

    /// [`BSpline::interpolate_at`], a cubic, its derivative held at either end where `ends` gives
    /// one, and joined only C¹ or C⁰ at each of `joins`: an inner point's index and the curve's
    /// derivative there before and after it. An end without a derivative is not-a-knot. A join
    /// whose two derivatives are one is a double knot, C¹, its derivative an extra condition; one
    /// whose two differ is a triple knot, C⁰, each derivative a condition on its own side. Either
    /// side of a join the cubic follows its own piece, and nothing of a jump in curvature or
    /// tangent there spreads into its neighbours' spans, as an interpolant C² throughout rings
    /// about one. A join that leaves a piece at a not-a-knot end fewer than three points, or one
    /// at a held end fewer than two, or comes out of order, is dropped; with nothing held it is
    /// [`BSpline::interpolate_at`]. A knot repeated with as many derivatives at the point there,
    /// and an end's derivative in place of its not-a-knot condition, meet the Schoenberg–Whitney
    /// conditions as the points alone do, so the system has one solution (C. de Boor, *A Practical
    /// Guide to Splines*, rev. ed., Springer, 2001).
    pub(crate) fn interpolate_held(
        points: &[Vec3],
        params: &[f64],
        ends: [Option<Vec3>; 2],
        joins: &[(usize, Vec3, Vec3)],
    ) -> Result<BSpline> {
        let n = points.len();
        let held = ends.iter().flatten().count();
        if params.len() != n || n + held < 4 {
            return BSpline::interpolate_at(points, params);
        }
        let (first, last) = (
            if ends[0].is_some() { 1 } else { 2 },
            if ends[1].is_some() {
                n - 2
            } else {
                n.saturating_sub(3)
            },
        );
        let mut kept: Vec<(usize, Vec3, Vec3)> = Vec::with_capacity(joins.len());
        for &(j, d0, d1) in joins {
            if j >= first && j <= last && kept.last().is_none_or(|k| k.0 < j) {
                kept.push((j, d0, d1));
            }
        }
        if kept.is_empty() && held == 0 {
            return BSpline::interpolate_at(points, params);
        }
        let mut knots = vec![params[0]; 4];
        let mut at = kept.iter().peekable();
        for (j, &t) in params.iter().enumerate().take(n - 1).skip(1) {
            if let Some(&&(_, d0, d1)) = at.peek().filter(|k| k.0 == j) {
                at.next();
                knots.extend(std::iter::repeat_n(t, if d0 == d1 { 2 } else { 3 }));
            } else if !(j == 1 && ends[0].is_none() || j == n - 2 && ends[1].is_none()) {
                knots.push(t);
            }
        }
        knots.extend([params[n - 1]; 4]);
        let shape = BSpline {
            degree: 3,
            ctrl: vec![Vec3::ZERO; knots.len() - 4],
            knots,
            periodic: false,
            spans: SpanCache::default(),
            polys: PolyCache::default(),
            last_span: SpanHint::default(),
        };
        let mut rows: Vec<SparseRow> = params.iter().map(|&t| shape.basis_row(t)).collect();
        let mut b: Vec<f64> = points.iter().flat_map(|p| p.to_array()).collect();
        let mut slope = |i: usize, t: f64, d: Vec3| {
            rows.push((i - 3, shape.basis_ders(i, t, 1)[1][..=3].to_vec()));
            b.extend(d.to_array());
        };
        for (k, t) in [(0, params[0]), (1, params[n - 1])] {
            if let Some(d) = ends[k] {
                slope(shape.span(t), t, d);
            }
        }
        for &(j, d0, d1) in &kept {
            let t = params[j];
            slope(shape.span(t), t, d1);
            if d0 != d1 {
                // The span that ends at the knot, the last whose start lies before it.
                let before = shape.knots.iter().rposition(|&k| k < t).unwrap_or(3);
                slope(before, t, d0);
            }
        }
        let x = solve_banded(rows, b, 3)?;
        let ctrl = x.chunks(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
        BSpline::new(3, shape.knots, ctrl)
    }

    /// The open cubic through `points` at chord-length parameters, with a knot at every inner
    /// point and each end's derivative that of the cubic through its four nearest points (the
    /// parabola through three when there are only three), the ends other modellers give a
    /// spline through points. Two points give a line.
    pub fn interpolate_bessel(points: &[Vec3]) -> Result<BSpline> {
        let n = points.len();
        if n < 3 {
            return BSpline::interpolate(points);
        }
        let t = chord_params(points, false)?;
        let mut knots = vec![t[0]; 4];
        knots.extend_from_slice(&t[1..n - 1]);
        knots.extend([t[n - 1]; 4]);
        let m = n + 2;
        let shape = BSpline {
            degree: 3,
            knots,
            ctrl: vec![Vec3::ZERO; m],
            periodic: false,
            spans: SpanCache::default(),
            polys: PolyCache::default(),
            last_span: SpanHint::default(),
        };
        // The derivative at `t[at]` of the polynomial through the points `idx` (Lagrange form).
        let slope = |idx: &[usize], at: usize| {
            let mut d = Vec3::ZERO;
            for &j in idx {
                let l = if j == at {
                    idx.iter()
                        .filter(|&&m| m != j)
                        .map(|&m| 1.0 / (t[j] - t[m]))
                        .sum::<f64>()
                } else {
                    idx.iter()
                        .filter(|&&m| m != j && m != at)
                        .map(|&m| (t[at] - t[m]) / (t[j] - t[m]))
                        .product::<f64>()
                        / (t[j] - t[at])
                };
                d += points[j] * l;
            }
            d
        };
        let k = n.min(4);
        let head: Vec<usize> = (0..k).collect();
        let tail: Vec<usize> = (n - k..n).collect();
        let (start, end) = (slope(&head, 0), slope(&tail, n - 1));
        let mut a = Vec::with_capacity(m);
        let mut b: Vec<f64> = Vec::with_capacity(3 * m);
        let put = |a: &mut Vec<_>, at: f64, der: usize| {
            let i = shape.span(at);
            let ders = shape.basis_ders(i, at, der);
            a.push((i - 3, ders[der][..=3].to_vec()));
        };
        put(&mut a, t[0], 0);
        b.extend(points[0].to_array());
        put(&mut a, t[0], 1);
        b.extend(start.to_array());
        for k in 1..n - 1 {
            put(&mut a, t[k], 0);
            b.extend(points[k].to_array());
        }
        put(&mut a, t[n - 1], 1);
        b.extend(end.to_array());
        put(&mut a, t[n - 1], 0);
        b.extend(points[n - 1].to_array());
        let x = solve_banded(a, b, 3)?;
        let ctrl = x.chunks(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
        BSpline::new(3, shape.knots, ctrl)
    }

    /// The closed C² cubic through `points` and back to the first, at chord-length parameters.
    pub fn interpolate_periodic(points: &[Vec3]) -> Result<BSpline> {
        if points.len() < 3 {
            return invalid("a periodic spline needs at least three points");
        }
        let params = chord_params(points, true)?;
        BSpline::interpolate_periodic_at(points, &params)
    }

    /// The closed C² cubic through `points` at `params[..n]`, back to the first at `params[n]`,
    /// one period on. Splines through different points at the same parameters share their knots.
    pub fn interpolate_periodic_at(points: &[Vec3], params: &[f64]) -> Result<BSpline> {
        let n = points.len();
        if n < 3 || params.len() != n + 1 || params.windows(2).any(|w| w[1] <= w[0]) {
            return invalid(
                "a periodic spline needs three or more points at increasing parameters",
            );
        }
        let period = params[n] - params[0];
        let p = 3;
        // Knots u_{-3} .. u_{n+3}, with u_{i+n} = u_i + period.
        let knot = |i: isize| -> f64 {
            let k = i.rem_euclid(n as isize) as usize;
            params[k] + period * (i.div_euclid(n as isize)) as f64
        };
        let knots: Vec<f64> = (-3..=(n as isize + 3)).map(knot).collect();
        let shape = BSpline {
            degree: p,
            knots,
            ctrl: vec![Vec3::ZERO; n + p],
            periodic: false,
            spans: SpanCache::default(),
            polys: PolyCache::default(),
            last_span: SpanHint::default(),
        };
        // Unknown `q` is control point `q + 1`, which puts each row's largest basis value, at the
        // point's own knot, on the diagonal as the cyclic solve wants.
        let rows = params[..n]
            .iter()
            .map(|&t| {
                let (first, vals) = shape.basis_row(t);
                ((first + n - 1) % n, vals)
            })
            .collect();
        let b: Vec<f64> = points.iter().flat_map(|p| p.to_array()).collect();
        let x = solve_cyclic(rows, b, 3)?;
        let mut ctrl: Vec<Vec3> = (0..n)
            .map(|i| {
                let q = (i + n - 1) % n;
                Vec3::new(x[3 * q], x[3 * q + 1], x[3 * q + 2])
            })
            .collect();
        for i in 0..p {
            ctrl.push(ctrl[i]);
        }
        Ok(BSpline {
            degree: p,
            knots: shape.knots,
            ctrl,
            periodic: true,
            spans: SpanCache::default(),
            polys: PolyCache::default(),
            last_span: SpanHint::default(),
        })
    }
}

impl BSpline {
    /// The closed cubic of period `knots[n + 3] − knots[3]` over `n` control points, its knots
    /// `u₋₃ … u_{n+3}` (`u_{i+n} = u_i + period`) and its control points the `n` with the first
    /// three repeated after them, as [`BSpline::interpolate_periodic_at`] makes them.
    pub fn periodic_cubic(knots: Vec<f64>, ctrl: Vec<Vec3>) -> Result<BSpline> {
        let n = ctrl.len().saturating_sub(3);
        if n < 3 || knots.len() != n + 7 || ctrl[n..] != ctrl[..3] {
            return invalid("a periodic cubic needs n + 7 knots and its first three points again");
        }
        BSpline::periodic(3, knots, ctrl)
    }

    /// The closed spline of `degree` (1 to 3) over `n` control points, its knots
    /// `u₋ₚ … u_{n+p}` with `u_{i+n} = u_i + period`, `p` the degree, and its control points the
    /// `n` with the first `p` repeated after them. It has no end: the curve is as smooth across
    /// `u₀`, where its parameter wraps, as across any other knot of the same multiplicity.
    pub fn periodic(degree: usize, knots: Vec<f64>, ctrl: Vec<Vec3>) -> Result<BSpline> {
        let p = degree;
        if p == 0 || p > MAX_DEGREE {
            return invalid("B-spline degree must be 1 to 3");
        }
        let n = ctrl.len().saturating_sub(p);
        if n <= p || knots.len() != n + 2 * p + 1 || ctrl[n..] != ctrl[..p] {
            return invalid(
                "a periodic spline of degree p needs more than p points, n + 2p + 1 knots and its \
                 first p points again",
            );
        }
        if knots.windows(2).any(|w| w[1] < w[0]) {
            return invalid("B-spline knots must not decrease");
        }
        let period = knots[n + p] - knots[p];
        let wraps = (0..=2 * p).all(|i| {
            let step = knots[i + n] - knots[i];
            (step - period).abs() <= 1e-9 * period
        });
        if !(period > 0.0 && wraps) {
            return invalid("a periodic spline's knots must repeat a period apart");
        }
        Ok(BSpline {
            degree: p,
            knots,
            ctrl,
            periodic: true,
            spans: SpanCache::default(),
            polys: PolyCache::default(),
            last_span: SpanHint::default(),
        })
    }

    /// This open spline with the knot `t` inserted `times` more, the curve unchanged: each
    /// insertion replaces the `p` control points whose spans hold `t` by `p + 1` on the lines
    /// between them (W. Boehm, "Inserting new knots into B-spline curves", Computer-Aided Design
    /// 12(4), 1980).
    pub(crate) fn with_knot(&self, t: f64, times: usize) -> Result<BSpline> {
        if self.periodic {
            return invalid("a knot is inserted into an open spline");
        }
        let p = self.degree;
        let (mut knots, mut ctrl) = (self.knots.clone(), self.ctrl.clone());
        for _ in 0..times {
            // The span [u_k, u_{k+1}) that holds `t`.
            let k = knots.partition_point(|&x| x <= t).saturating_sub(1);
            if k < p || k >= ctrl.len() {
                return invalid("a knot is inserted inside the spline's domain");
            }
            let mut next = Vec::with_capacity(ctrl.len() + 1);
            for i in 0..=ctrl.len() {
                next.push(if i + p <= k {
                    ctrl[i]
                } else if i > k {
                    ctrl[i - 1]
                } else {
                    let a = (t - knots[i]) / (knots[i + p] - knots[i]);
                    ctrl[i - 1] * (1.0 - a) + ctrl[i] * a
                });
            }
            knots.insert(k + 1, t);
            ctrl = next;
        }
        BSpline::new(p, knots, ctrl)
    }

    /// This open spline's piece from `a` to `b` inside its domain, as a spline clamped at both:
    /// each inserted until it has `p` knots, where the curve passes through a control point, and
    /// the control points from the one to the other kept.
    pub(crate) fn segment(&self, a: f64, b: f64) -> Result<BSpline> {
        let p = self.degree;
        // An end on a knot to rounding is on it: one inserted beside it would leave a span too
        // short to carry a direction. Where another span's parameters run far longer, an end may
        // be that near a knot in them and far from it along the curve: it stays where it is.
        let (lo, hi) = self.domain();
        let near = 1e-9 * (hi - lo);
        let snap = |t: f64| {
            self.knots
                .iter()
                .copied()
                .min_by(|j, k| (j - t).abs().total_cmp(&(k - t).abs()))
                .filter(|&k| {
                    let speed = self.eval_ders(t, 1)[1].norm();
                    (k - t).abs() <= near.min(tol::param(speed))
                })
                .unwrap_or(t)
        };
        // A piece whose two ends are both on one knot keeps its own ends.
        let (a, b) = match (snap(a), snap(b)) {
            (x, y) if x < y => (x, y),
            _ if a < b => (a, b),
            _ => return invalid("a spline's piece has a length"),
        };
        let count = |s: &BSpline, t: f64| s.knots.iter().filter(|&&x| x == t).count();
        let s = self.with_knot(a, p.saturating_sub(count(self, a)))?;
        let s = s.with_knot(b, p.saturating_sub(count(&s, b)))?;
        let (Some(first_a), Some(first_b)) = (
            s.knots.iter().position(|&x| x == a),
            s.knots.iter().position(|&x| x == b),
        ) else {
            return invalid("a spline's piece lies inside its domain");
        };
        // The control point the curve passes through at `a` is `p` before its last knot there;
        // the one at `b` is the one before its first knot there.
        let (from, to) = (first_a + count(&s, a) - 1 - p, first_b - 1);
        let mut knots = vec![a; p + 1];
        knots.extend(s.knots.iter().copied().filter(|&x| x > a && x < b));
        knots.extend(vec![b; p + 1]);
        BSpline::new(p, knots, s.ctrl[from..=to].to_vec())
    }

    /// This periodic spline as an open one clamped at `lo` and a period on: its knots and
    /// control points unrolled over two periods, and that piece of them kept.
    pub(crate) fn opened_at(&self, lo: f64) -> Result<BSpline> {
        let Some(period) = self.period() else {
            return invalid("an open spline is opened at a point");
        };
        let p = self.degree;
        let n = self.ctrl.len() - p;
        let ctrl: Vec<Vec3> = (0..2 * n + p).map(|i| self.ctrl[i % n]).collect();
        let knots: Vec<f64> = (0..=2 * n + 2 * p)
            .map(|j| {
                if j <= n + 2 * p {
                    self.knots[j]
                } else {
                    self.knots[j - n] + period
                }
            })
            .collect();
        let (d0, _) = self.domain();
        let lo = d0 + (lo - d0).rem_euclid(period);
        BSpline::new(p, knots, ctrl)?.segment(lo, lo + period)
    }

    /// The closed uniform spline of `degree` (1 to 3) on the control polygon `points`, taken in
    /// order and closing back on the first: one knot span to each point, `u_i = i`, so the
    /// period is the number of points. A quadratic's span from `u = i` to `i + 1` runs from the
    /// middle of the side from point `i` to point `i + 1` to the middle of the next side, tangent
    /// to both.
    pub fn periodic_uniform(degree: usize, points: &[Vec3]) -> Result<BSpline> {
        let n = points.len();
        if n <= degree {
            return invalid("a periodic spline needs more points than its degree");
        }
        let knots = (0..=n + 2 * degree)
            .map(|i| i as f64 - degree as f64)
            .collect();
        let ctrl = (0..n + degree).map(|i| points[i % n]).collect();
        BSpline::periodic(degree, knots, ctrl)
    }
}

pub(crate) fn chord_params(points: &[Vec3], closed: bool) -> Result<Vec<f64>> {
    let mut params = vec![0.0];
    let n = points.len();
    let count = if closed { n } else { n - 1 };
    for i in 0..count {
        let d = points[i].dist(points[(i + 1) % n]);
        if d <= tol::LINEAR {
            return invalid("interpolation points must be distinct");
        }
        params.push(params[i] + d);
    }
    Ok(params)
}

/// The stationary points in one piece of a coordinate whose derivative is `g0`, `g1`, `g2` at the
/// piece's start, middle and end: `g(lo + s·(hi − lo)) = g0 + b·s + a·s²` on s ∈ [0, 1].
fn extremes_on_piece(
    out: &mut Vec<f64>,
    (g0, g1, g2): (f64, f64, f64),
    lo: f64,
    hi: f64,
    t0: f64,
    t1: f64,
) {
    let qa = 2.0 * g0 - 4.0 * g1 + 2.0 * g2;
    let qb = -3.0 * g0 + 4.0 * g1 - g2;
    let scale = g0.abs().max(g1.abs()).max(g2.abs());
    if scale == 0.0 {
        return;
    }
    let mut ss = Vec::new();
    if qa.abs() <= 1e-14 * scale {
        if qb.abs() > 1e-14 * scale {
            ss.push(-g0 / qb);
        }
    } else {
        let disc = qb * qb - 4.0 * qa * g0;
        if disc >= 0.0 {
            let q = -0.5 * (qb + qb.signum() * disc.sqrt());
            ss.push(q / qa);
            if q != 0.0 {
                ss.push(g0 / q);
            }
        }
    }
    for s in ss {
        let t = lo + s * (hi - lo);
        if (0.0..=1.0).contains(&s) && t > t0 && t < t1 && !out.contains(&t) {
            out.push(t);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cubic_held_at_its_ends_has_the_interpolant_s_knots_and_the_slopes_given() {
        // A helix through nine points, its true derivative given at either end.
        let f = |t: f64| Vec3::new(t.cos(), t.sin(), 0.3 * t);
        let d = |t: f64| Vec3::new(-t.sin(), t.cos(), 0.3);
        let params: Vec<f64> = (0..=8).map(|i| 0.2 * i as f64).collect();
        let points: Vec<Vec3> = params.iter().map(|&t| f(t)).collect();
        let free = BSpline::interpolate_at(&points, &params).unwrap();
        let ends = [Some(d(0.0)), Some(d(1.6))];
        let held = BSpline::interpolate_ends_held(&points, &params, ends).unwrap();
        assert_eq!(held.knots(), free.knots());
        assert_eq!(held.control_points().len(), free.control_points().len());
        for (t, want) in [(0.0, d(0.0)), (1.6, d(1.6))] {
            assert!((held.eval_ders(t, 1)[1] - want).norm() <= 1e-12);
        }
        // Through every point but the one next to each end, which it passes as near as a cubic
        // over two steps comes to the helix: within the fourth power of the step.
        for (i, (&t, &p)) in params.iter().zip(&points).enumerate() {
            let miss = held.eval(t).dist(p);
            if i == 1 || i == 7 {
                assert!(miss <= 0.2f64.powi(4), "point {i} missed by {miss:e}");
            } else {
                assert!(miss <= 1e-13, "point {i} missed by {miss:e}");
            }
        }
        // Held at one end only, it passes through the point next to the other.
        let one = BSpline::interpolate_ends_held(&points, &params, [ends[0], None]).unwrap();
        assert!((one.eval_ders(0.0, 1)[1] - d(0.0)).norm() <= 1e-12);
        assert!(one.eval(params[7]).dist(points[7]) <= 1e-13);
        // Held at neither, it is the interpolant.
        let none = BSpline::interpolate_ends_held(&points, &params, [None, None]).unwrap();
        assert_eq!(none.control_points(), free.control_points());
    }

    #[test]
    fn a_periodic_uniform_quadratic_rounds_its_polygon_from_side_middle_to_side_middle() {
        let square = [
            Vec3::new(10.0, 10.0, 0.0),
            Vec3::new(-10.0, 10.0, 0.0),
            Vec3::new(-10.0, -10.0, 0.0),
            Vec3::new(10.0, -10.0, 0.0),
        ];
        let c = BSpline::periodic_uniform(2, &square).unwrap();
        assert_eq!(c.domain(), (0.0, 4.0));
        assert_eq!(c.period(), Some(4.0));
        for i in 0..4 {
            let (a, b, z) = (square[i], square[(i + 1) % 4], square[(i + 2) % 4]);
            let t = i as f64;
            // The span's ends are the sides' middles; its middle is (a + 6b + z)/8, the uniform
            // quadratic's basis at its span's middle being 1/8, 6/8 and 1/8.
            assert!(c.eval(t).dist((a + b) * 0.5) < 1e-12);
            assert!(c.eval(t + 0.5).dist((a + b * 6.0 + z) / 8.0) < 1e-12);
            // Tangent to the side at its middle, both sides of the knot, and across the wrap.
            let [_, d, _] = c.eval_ders(t, 1);
            assert!(d.cross(b - a).norm() < 1e-9 && d.dot(b - a) > 0.0);
            let [_, before, _] = c.eval_ders(t - 1e-9 + if i == 0 { 4.0 } else { 0.0 }, 1);
            assert!(before.dist(d) < 1e-6 * d.norm());
        }
        assert!(BSpline::periodic_uniform(2, &square[..2]).is_err());
        let skewed = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.5, 6.0, 7.0, 8.0];
        let ctrl: Vec<Vec3> = (0..6).map(|i| square[i % 4]).collect();
        assert!(BSpline::periodic(2, skewed, ctrl).is_err());
    }

    fn ellipse_points(n: usize) -> Vec<Vec3> {
        (0..n)
            .map(|i| {
                let a = std::f64::consts::TAU * i as f64 / n as f64;
                Vec3::new(30.0 * a.cos(), 20.0 * a.sin(), 0.0)
            })
            .collect()
    }

    #[test]
    fn a_box_holds_every_point_of_its_range_and_touches_its_extremes() {
        let pts: Vec<Vec3> = (0..40)
            .map(|i| {
                let t = i as f64 * 0.37;
                Vec3::new(t.cos() * (2.0 + t * 0.1), t.sin() * 1.5, (2.0 * t).sin())
            })
            .collect();
        let c = BSpline::interpolate(&pts).unwrap();
        let (a, b) = c.domain();
        for (t0, t1) in [
            (a, b),
            (a + 0.3 * (b - a), a + 0.35 * (b - a)),
            (0.5, 0.5 + 1e-3),
        ] {
            let bb = c.bbox(t0, t1);
            let mut dense = Aabb::EMPTY;
            for i in 0..=4000 {
                dense.add(c.eval(t0 + (t1 - t0) * i as f64 / 4000.0));
            }
            for k in 0..3 {
                assert!(bb.min[k] <= dense.min[k] + 1e-12 && bb.max[k] >= dense.max[k] - 1e-12);
                assert!(dense.min[k] - bb.min[k] < 1e-4 && bb.max[k] - dense.max[k] < 1e-4);
            }
        }
    }

    #[test]
    fn open_cubic_passes_through_its_points_and_its_derivative_matches_differences() {
        let pts: Vec<Vec3> = (0..7)
            .map(|i| Vec3::new(i as f64, (i as f64 * 0.7).sin() * 3.0, 0.0))
            .collect();
        let s = BSpline::interpolate(&pts).unwrap();
        let params = chord_params(&pts, false).unwrap();
        for (p, &t) in pts.iter().zip(&params) {
            assert!(s.eval(t).dist(*p) < 1e-12);
        }
        let t = 2.3;
        let h = 1e-6;
        let [_, d1, d2] = s.eval_ders(t, 2);
        let fd = (s.eval(t + h) - s.eval(t - h)) / (2.0 * h);
        let fd2 = (s.eval(t + h) - s.eval(t) * 2.0 + s.eval(t - h)) / (h * h);
        assert!(d1.dist(fd) < 1e-7, "{d1:?} {fd:?}");
        assert!(d2.dist(fd2) < 1e-3, "{d2:?} {fd2:?}");
    }

    #[test]
    fn periodic_cubic_closes_smoothly_through_ellipse_points() {
        let pts = ellipse_points(72);
        let s = BSpline::interpolate_periodic(&pts).unwrap();
        let (a, b) = s.domain();
        let params = chord_params(&pts, true).unwrap();
        for (p, &t) in pts.iter().zip(&params) {
            assert!(s.eval(t).dist(*p) < 1e-12);
        }
        let [p0, d0, dd0] = s.eval_ders(a, 2);
        let [p1, d1, dd1] = s.eval_ders(b - 1e-12, 2);
        assert!(p0.dist(p1) < 1e-9);
        assert!(d0.dist(d1) < 1e-9);
        assert!(dd0.dist(dd1) < 1e-6);
        // Between samples the interpolant stays within 1e-5 of the ellipse.
        for i in 0..720 {
            let q = s.eval(a + (b - a) * (i as f64 + 0.5) / 720.0);
            let r = (q.x / 30.0).powi(2) + (q.y / 20.0).powi(2);
            assert!((r - 1.0).abs() < 2e-5, "{r}");
        }
    }

    #[test]
    fn ends_take_the_tangent_of_the_cubic_through_their_four_nearest_points() {
        let pts: Vec<Vec3> = (0..6)
            .map(|i| Vec3::new(i as f64, (i as f64 * 0.9).sin() * 2.0, 0.1 * i as f64))
            .collect();
        let s = BSpline::interpolate_bessel(&pts).unwrap();
        assert_eq!(s.control_points().len(), pts.len() + 2);
        let t = chord_params(&pts, false).unwrap();
        for (p, &u) in pts.iter().zip(&t) {
            assert!(s.eval(u).dist(*p) < 1e-12);
        }
        // Four points determine the cubic, so their own spline is it and its end tangents match.
        let four = BSpline::interpolate_bessel(&pts[..4]).unwrap();
        let tf = chord_params(&pts[..4], false).unwrap();
        assert!(s.eval_ders(t[0], 1)[1].dist(four.eval_ders(tf[0], 1)[1]) < 1e-12);
        let mid = 0.5 * (tf[1] + tf[2]);
        let lagrange: Vec3 = (0..4)
            .map(|j| {
                let l: f64 = (0..4)
                    .filter(|&m| m != j)
                    .map(|m| (mid - tf[m]) / (tf[j] - tf[m]))
                    .product();
                pts[j] * l
            })
            .fold(Vec3::ZERO, |a, b| a + b);
        assert!(four.eval(mid).dist(lagrange) < 1e-12);
        let tail = BSpline::interpolate_bessel(&pts[2..]).unwrap();
        let tt = chord_params(&pts[2..], false).unwrap();
        let end = s.eval_ders(t[5], 1)[1];
        assert!(end.dist(tail.eval_ders(tt[3], 1)[1]) < 1e-12);
        let three = BSpline::interpolate_bessel(&pts[..3]).unwrap();
        assert!(three.eval(t[1]).dist(pts[1]) < 1e-12);
    }

    fn wobbly_ring() -> BSpline {
        let pts: Vec<Vec3> = (0..90)
            .map(|i| {
                let a = std::f64::consts::TAU * i as f64 / 90.0;
                let r = 30.0 + 1.5 * (9.0 * a).cos();
                Vec3::new(r * a.cos(), r * a.sin(), 0.0)
            })
            .collect();
        BSpline::interpolate_periodic(&pts).unwrap()
    }

    /// A fixed generator, uniform in `[0, 1)`.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// The span by halving the whole knot range, with no hint.
    fn span_by_halving(c: &BSpline, t: f64) -> usize {
        let (p, m) = (c.degree, c.ctrl.len());
        if t >= c.knots[m] || t <= c.knots[p] {
            return c.span(t);
        }
        let (mut lo, mut hi) = (p, m);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if t < c.knots[mid] { hi = mid } else { lo = mid }
        }
        lo
    }

    #[test]
    fn the_span_hint_keeps_the_auto_traits() {
        fn shared<T: Send + Sync + std::panic::UnwindSafe + std::panic::RefUnwindSafe>() {}
        shared::<BSpline>();
    }

    #[test]
    fn span_from_the_last_finds_the_span_halving_does() {
        // Knots even and wildly uneven, repeated up to the degree, at every knot in order, a bit
        // either side of it, at random and off the ends, so the hint is right, one short and
        // anywhere: only comparisons decide a span, so the two searches must agree exactly.
        let mut rng = Lcg(0x5a17);
        for case in 0..400 {
            let p = 1 + case % 3;
            let n = p + 1 + (rng.next() * 40.0) as usize;
            let mut knots = vec![0.0; p + 1];
            let mut k = 0.0;
            while knots.len() < n {
                let step = match case % 4 {
                    0 => 1.0,
                    1 => rng.next() + 0.5,
                    2 => 10f64.powf(6.0 * rng.next() - 3.0),
                    _ => (rng.next() < 0.3) as u8 as f64 * rng.next(),
                };
                k += step;
                let room = knots.len() - knots.iter().rposition(|&x| x != k).unwrap_or(0);
                if room <= p {
                    knots.push(k);
                }
            }
            k += 1.0;
            knots.extend(std::iter::repeat_n(k, p + 1));
            let ctrl = vec![Vec3::ZERO; knots.len() - p - 1];
            let c = BSpline::new(p, knots, ctrl).unwrap();
            let mut ts: Vec<f64> = c.knots.clone();
            for &x in &c.knots {
                ts.push(f64::from_bits(x.to_bits() + 1));
                ts.push(x - f64::EPSILON * x.abs().max(1.0));
            }
            ts.extend((0..300).map(|_| -0.5 + (k + 1.0) * rng.next()));
            ts.extend([f64::NAN, f64::INFINITY, -f64::INFINITY]);
            for t in ts {
                assert_eq!(
                    c.span(t),
                    span_by_halving(&c, t),
                    "t = {t} in {:?}",
                    c.knots
                );
            }
        }
    }

    #[test]
    fn span_series_in_small_arrays_is_the_full_size_series() {
        // A cubic's polynomials, from arrays sized to it, against those sized to the highest
        // degree, bit for bit: the recurrence does the same sums at either size.
        let mut rng = Lcg(0xc0b1c);
        for case in 0..300 {
            let p = 1 + case % 3;
            let mut knots = vec![0.0; p + 1];
            for _ in 0..12 {
                let last = *knots.last().unwrap();
                knots.push(last + (rng.next() < 0.8) as u8 as f64 * (0.01 + rng.next()));
            }
            let end = knots.last().unwrap() + 1.0;
            knots.extend(std::iter::repeat_n(end, p + 1));
            for i in p..knots.len() - p - 1 {
                if knots[i + 1] <= knots[i] {
                    continue;
                }
                for at_end in [false, true] {
                    let small = super::super::nurbs::span_series::<W>(p, &knots, i, at_end);
                    let full = super::super::nurbs::span_poly(p, &knots, i, at_end);
                    let wide = super::super::nurbs::span_series::<16>(p, &knots, i, at_end);
                    for j in 0..W {
                        for k in 0..W {
                            let want = if j <= p && k <= p { full[j][k] } else { 0.0 };
                            assert_eq!(small[j][k].to_bits(), want.to_bits());
                            assert_eq!(small[j][k].to_bits(), wide[j][k].to_bits());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn span_polynomials_agree_with_the_basis_recurrence() {
        // The point and both derivatives, at every knot, inside each span and past a periodic
        // spline's ends: an interpolated ring, an open cubic, a quadratic with a double knot (C⁰
        // there) and a polyline.
        let pts = |n: usize| -> Vec<Vec3> {
            (0..n)
                .map(|i| {
                    let x = i as f64;
                    Vec3::new(x * 3.1, (x * 0.7).sin() * 4.0, x * x * 0.05)
                })
                .collect()
        };
        let mut splines = vec![wobbly_ring(), BSpline::interpolate(&pts(11)).unwrap()];
        let ctrl = pts(6);
        splines.push(
            BSpline::new(
                2,
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 2.5, 4.0, 4.0, 4.0],
                ctrl.clone(),
            )
            .unwrap(),
        );
        splines.push(BSpline::new(1, vec![0.0, 0.0, 1.0, 2.0, 3.0, 4.5, 5.0, 5.0], ctrl).unwrap());
        for c in &splines {
            let (a, b) = c.domain();
            let mut ts: Vec<f64> = c.knots().to_vec();
            ts.extend((0..=97).map(|k| a + (b - a) * (k as f64 / 97.0)));
            if c.is_periodic() {
                ts.extend([a - 0.3 * (b - a), b + 0.7 * (b - a)]);
            }
            for &t in &ts {
                if !c.is_periodic() && (t < a || t > b) {
                    continue;
                }
                let got = c.eval_ders(t, 2);
                let want = c.eval_ders_by_basis(t, 2);
                for (k, tol) in [1e-12, 1e-11, 1e-10].into_iter().enumerate() {
                    let size = 1.0 + want[k].norm();
                    assert!(
                        got[k].dist(want[k]) <= tol * size,
                        "order {k} at {t}: {:?} against {:?}",
                        got[k],
                        want[k]
                    );
                }
            }
        }
    }

    #[test]
    fn nearest_points_match_dense_sampling() {
        let s = wobbly_ring();
        let (a, b) = s.domain();
        let ranges = [(a, b), (a - 7.0, a + 5.0), (a + 40.0, a + 41.0)];
        let points = [
            Vec3::new(0.3, -0.2, 0.0),
            Vec3::new(31.0, 2.0, 4.0),
            Vec3::new(-50.0, 10.0, -3.0),
            Vec3::new(5.0, 28.0, 1.0),
        ];
        for (t0, t1) in ranges {
            for p in points {
                for along in [None, Some(Vec3::Z)] {
                    let flat = |v: Vec3| along.map_or(v, |d: Vec3| v - d * v.dot(d));
                    let dist = |t: f64| flat(s.eval(t) - p).norm();
                    let t = s.nearest(p, along, t0, t1);
                    assert!(t >= t0 && t <= t1);
                    let dense = (0..=4000)
                        .map(|i| dist(t0 + (t1 - t0) * i as f64 / 4000.0))
                        .fold(f64::INFINITY, f64::min);
                    assert!(dist(t) <= dense + 1e-12, "{p:?} {t0} {t1}");
                }
            }
        }
    }

    #[test]
    fn extremes_are_every_stationary_point() {
        let s = wobbly_ring();
        let (a, b) = s.domain();
        for dir in [Vec3::X, Vec3::new(0.6, 0.8, 0.0)] {
            for (t0, t1) in [(a, b), (a - 7.0, a + 5.0)] {
                let ts = s.extremes(dir, t0, t1);
                let g = |t: f64| s.eval_ders(t, 1)[1].dot(dir);
                for &t in &ts {
                    assert!(t > t0 && t < t1);
                    assert!(g(t).abs() < 1e-9, "{t} {}", g(t));
                }
                // A derivative of exactly zero at an end of the window is no change inside it.
                let n = 5000;
                let changes = (0..n)
                    .filter(|&i| {
                        let x = |i: usize| t0 + (t1 - t0) * i as f64 / n as f64;
                        let (g0, g1) = (g(x(i)), g(x(i + 1)));
                        let at_an_end = (i == 0 && g0 == 0.0) || (i + 1 == n && g1 == 0.0);
                        !at_an_end && (g0 < 0.0) != (g1 < 0.0)
                    })
                    .count();
                assert_eq!(ts.len(), changes);
            }
        }
    }

    #[test]
    fn three_points_give_a_quadratic() {
        let pts = [
            Vec3::ZERO,
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
        ];
        let s = BSpline::interpolate(&pts).unwrap();
        assert_eq!(s.degree(), 2);
        assert!(s.eval(s.domain().1).dist(pts[2]) < 1e-14);
    }

    #[test]
    fn a_knot_inserted_a_piece_cut_out_and_a_closed_spline_opened_leave_the_curve_as_it_was() {
        let pts: Vec<Vec3> = (0..9)
            .map(|i| {
                let t = i as f64 * 0.7;
                Vec3::new(t.cos() * (2.0 + 0.3 * t), t.sin(), 0.2 * t * t)
            })
            .collect();
        let s = BSpline::interpolate(&pts).unwrap();
        let (lo, hi) = s.domain();
        let at = |f: f64| lo + (hi - lo) * f;
        let same = |a: &BSpline, b: &BSpline, (t0, t1): (f64, f64)| {
            (0..=200)
                .map(|i| {
                    let t = t0 + (t1 - t0) * i as f64 / 200.0;
                    a.eval(t).dist(b.eval(t))
                })
                .fold(0.0, f64::max)
        };
        // Once, three times, and at a knot already there.
        for (t, times) in [(at(0.37), 1), (at(0.61), 3), (s.knots()[5], 2)] {
            let k = s.with_knot(t, times).unwrap();
            assert_eq!(k.knots().len(), s.knots().len() + times);
            assert!(same(&s, &k, (lo, hi)) < 1e-13, "{t} x{times}");
        }
        let piece = s.segment(at(0.2), at(0.8)).unwrap();
        assert_eq!(piece.domain(), (at(0.2), at(0.8)));
        assert!(same(&s, &piece, piece.domain()) < 1e-13);
        // A closed one opened inside a span and at one of its knots runs once round from there.
        let ring = BSpline::interpolate_periodic(&pts).unwrap();
        let (r0, r1) = ring.domain();
        let period = r1 - r0;
        for lo in [r0 + 0.3 * period, ring.knots()[6], r0] {
            let open = ring.opened_at(lo).unwrap();
            assert!(!open.is_periodic());
            assert!(
                (open.domain().0 - lo).abs() < 1e-12
                    && (open.domain().1 - lo - period).abs() < 1e-12
            );
            assert!(same(&ring, &open, open.domain()) < 1e-12, "{lo}");
        }
    }

    #[test]
    fn a_piece_keeps_its_ends_beside_a_far_longer_span_and_where_it_is_a_hair_long() {
        let hair = 1e-12;
        for (end, pieces) in [
            (1e10, [(0.0, 0.5), (0.25, 0.75), (0.5, 1e10)]),
            (2.0, [(0.0, hair), (1.0, 1.0 + hair), (2.0 - hair, 2.0)]),
        ] {
            let ctrl = [0.0, 10.0, 20.0].map(|x| Vec3::X * x).to_vec();
            let s = BSpline::new(1, vec![0.0, 0.0, 1.0, end, end], ctrl).unwrap();
            for (a, b) in pieces {
                let piece = s.segment(a, b).unwrap();
                assert_eq!(piece.domain(), (a, b));
                for t in [a, 0.5 * (a + b), b] {
                    assert!(piece.eval(t).dist(s.eval(t)) < 1e-13, "{t} of {a}..{b}");
                }
            }
        }
        // One that turns back through its start at t = 0.4, a knot that near only in space.
        let ctrl = [0.0, -2.0, 6.0, 7.0, 8.0].map(|x| Vec3::X * x).to_vec();
        let s = BSpline::new(2, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1e10, 1e10, 1e10], ctrl).unwrap();
        assert_eq!(s.segment(0.4, 0.8).unwrap().domain(), (0.4, 0.8));
    }
}
