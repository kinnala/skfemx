//! The pipe about a plane curve, its B-spline surface, and the tube of the points near an edge
//! built on it. A tube whose radius is below its spine's radius of curvature has, by Pappus and
//! Guldin's theorem, the disc's area times the spine's length for its volume, and the circle's
//! length times the spine's for its side's area; the lengths are found by Gauss–Legendre
//! quadrature in the test. The side is fitted along the spine, so the volume is held to what the
//! fit allows; the area, which the fit's distance alone does not bound, to a part in 10⁹, as found.

use std::f64::consts::{PI, TAU};

use super::tube_along;
use crate::{
    Error, check,
    geom::{BSpline, Curve, Ellipse, PIPE_FIT, Pipe, Surface},
    math::{Frame, Point3, Vec3},
    measure, step,
};

/// The length of `c` over `(a, b)`: five-point Gauss–Legendre on 512 panels to each smooth piece
/// between its breakpoints, where its speed's derivatives jump.
fn length(c: &Curve, (a, b): (f64, f64)) -> f64 {
    let mut cuts = vec![a];
    cuts.extend(c.breakpoints(a, b));
    cuts.push(b);
    cuts.windows(2).map(|w| piece_length(c, (w[0], w[1]))).sum()
}

fn piece_length(c: &Curve, (a, b): (f64, f64)) -> f64 {
    let x = [0.0, 0.5384693101056831, 0.906179845938664];
    let w = [0.5688888888888889, 0.47862867049936647, 0.23692688505618908];
    let panels = 512;
    let mut sum = 0.0;
    for k in 0..panels {
        let (lo, hi) = (
            a + (b - a) * k as f64 / panels as f64,
            a + (b - a) * (k + 1) as f64 / panels as f64,
        );
        let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
        for (i, &xi) in x.iter().enumerate() {
            let ts = if xi == 0.0 {
                vec![mid]
            } else {
                vec![mid - half * xi, mid + half * xi]
            };
            for t in ts {
                sum += half * w[i] * c.d1(t).1.norm();
            }
        }
    }
    sum
}

/// The ellipse of semi-axes `a` along x and `b` along y about `(1, 2, 3)`, in a plane tilted off
/// the axes.
fn ellipse(a: f64, b: f64) -> Curve {
    let frame = Frame::new(
        Point3::new(1.0, 2.0, 3.0),
        Vec3::new(0.3, -0.2, 1.0),
        Vec3::new(1.0, 0.5, 0.0),
    )
    .unwrap();
    Curve::Ellipse(Ellipse {
        frame,
        major: a,
        minor: b,
    })
}

/// That `tube`'s volume is the disc's area times the spine's length `len`, to within what its
/// side's fit allows: the side lies within [`PIPE_FIT`] of the pipe, so the tube holds the one of
/// radius `r − PIPE_FIT` and lies in the one of `r + PIPE_FIT`, whose volumes differ from its own
/// by `πL(2r·PIPE_FIT ± PIPE_FIT²)`; and a part in 10¹² for the measure's own quadrature.
fn assert_tube_volume(tube: &crate::topo::Brep, r: f64, len: f64) {
    let (got, want) = (measure::volume(tube), PI * r * r * len);
    let fit = PI * len * (2.0 * r * PIPE_FIT + PIPE_FIT * PIPE_FIT);
    assert!(
        (got - want).abs() <= fit + 1e-12 * want,
        "volume: {got} vs {want}, off by {:e}, the fit allowing {fit:e}",
        (got - want).abs()
    );
}

fn assert_close(got: f64, want: f64, rel: f64, what: &str) {
    assert!(
        (got - want).abs() <= rel * want.abs(),
        "{what}: {got} vs {want}"
    );
}

/// How far `p` is from the pipe of radius `r` about `spine`, a closed curve of period 2π: its
/// distance from the spine's nearest point less the radius, the pipe being regular where `r` is
/// below the spine's least radius of curvature and half its least distance from itself.
fn off_pipe(spine: &Curve, r: f64, p: Point3) -> f64 {
    let t = spine.project(p, 0.0, TAU);
    (p.dist(spine.eval(t)) - r).abs()
}

#[test]
fn a_pipes_surface_is_round_exactly_and_within_its_fit_along_the_spine() {
    let spine = ellipse(10.0, 6.0);
    let r = 1.5;
    let pipe = Pipe::new(spine.clone(), (0.0, TAU), r).unwrap();
    let start = 0.7;
    let surface = Surface::Nurbs(Box::new(pipe.fitted(start).unwrap()));
    // Closed round the ellipse and round the pipe.
    assert!((surface.u_period().unwrap() - TAU).abs() <= 1e-12);
    assert!((surface.v_period().unwrap() - 1.0).abs() <= 1e-12);
    // Points off the fit's nodes, which fall at whole steps, at every eighth of a turn and
    // between: within the fit of the pipe, measured by the exact distance to it; outward-facing;
    // starting each circle at the angle asked.
    for i in 0..97 {
        let u = TAU * (i as f64 + 0.37) / 97.0;
        let (c, d) = spine.d1(u);
        for j in 0..=32 {
            let v = j as f64 / 32.0;
            let p = surface.eval(u, v);
            let off = off_pipe(&spine, r, p);
            assert!(off <= PIPE_FIT, "({u}, {v}): {off}");
            let radial = (p - c) * (1.0 / r);
            assert!(surface.normal(u, v).dot(radial) >= 1.0 - 1e-6);
            // Each section is a circle about a point near the spine's, square to it.
            assert!((p - c).dot(d).abs() <= 2.0 * PIPE_FIT * d.norm() + 1e-12);
        }
        assert!(surface.eval(u, 0.0).dist(pipe.at(u, start)) <= PIPE_FIT);
        assert!(surface.eval(u, 0.25).dist(pipe.at(u, start + 0.5 * PI)) <= PIPE_FIT);
    }
}

#[test]
fn a_tube_about_an_elliptic_arc_holds_the_disc_along_its_length() {
    // The ellipse 10 × 6 bends no tighter than 6²/10 = 3.6, so a tube of radius 1.5 does not fold.
    let spine = ellipse(10.0, 6.0);
    let (r, range) = (1.5, (0.4, 2.9));
    let tube = tube_along(&spine, range, r, "t").unwrap();
    assert!(check::check(&tube).is_empty(), "{:?}", check::check(&tube));
    let len = length(&spine, range);
    assert_tube_volume(&tube, r, len);
    assert_close(
        measure::area(&tube),
        2.0 * PI * r * len + 2.0 * PI * r * r,
        1e-9,
        "area",
    );
    // It meshes watertight, its mesh's volume within its area times the deflection.
    let opt = crate::mesh::MeshOptions::new(0.01, 0.2);
    let m = crate::mesh::tessellate(&tube, &opt).unwrap();
    let solid = tube.solid_ids().next().unwrap();
    let rep = crate::mesh::report(&tube, &m, solid);
    assert!(rep.watertight(), "{rep:?}");
    let want = PI * r * r * len;
    assert!((rep.volume.abs() - want).abs() <= measure::area(&tube) * 0.01);
}

#[test]
fn a_tube_about_a_whole_ellipse_closes_on_itself() {
    let spine = ellipse(10.0, 6.0);
    let r = 1.5;
    let tube = tube_along(&spine, (0.0, TAU), r, "t").unwrap();
    assert!(check::check(&tube).is_empty(), "{:?}", check::check(&tube));
    assert_eq!(tube.face_count(), 1);
    let len = length(&spine, (0.0, TAU));
    assert_tube_volume(&tube, r, len);
    assert_close(measure::area(&tube), 2.0 * PI * r * len, 1e-9, "area");
}

#[test]
fn a_tube_about_a_plane_spline_holds_the_disc_along_its_length() {
    // A cubic in the plane z = 2 that bends gently: its control polygon turns little.
    let p = |x: f64, y: f64| Vec3::new(x, y, 2.0);
    let knots = vec![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0];
    let ctrl = vec![p(0., 0.), p(4., 1.), p(8., 3.), p(12., 3.), p(16., 1.)];
    let spine = Curve::BSpline(BSpline::new(3, knots, ctrl).unwrap());
    let r = 0.5;
    let tube = tube_along(&spine, (0.0, 1.0), r, "t").unwrap();
    assert!(check::check(&tube).is_empty(), "{:?}", check::check(&tube));
    let len = length(&spine, (0.0, 1.0));
    assert_tube_volume(&tube, r, len);
}

#[test]
fn a_tube_wider_than_its_spines_bend_is_refused() {
    // The ellipse 10 × 2 bends to a radius of 2²/10 = 0.4 at the ends of its long axis.
    let spine = ellipse(10.0, 2.0);
    assert!(matches!(
        tube_along(&spine, (0.0, TAU), 1.0, "t"),
        Err(Error::Unsupported(_))
    ));
    assert!(tube_along(&spine, (0.0, TAU), 0.3, "t").is_ok());
    // A curve off every plane has no pipe.
    let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let twisted = vec![
        Vec3::new(0., 0., 0.),
        Vec3::new(1., 0., 1.),
        Vec3::new(2., 1., 0.),
        Vec3::new(3., 0., 1.),
    ];
    let spine = Curve::BSpline(BSpline::new(3, knots, twisted).unwrap());
    assert!(matches!(
        tube_along(&spine, (0.0, 1.0), 0.1, "t"),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn a_tube_written_to_step_reads_back_within_the_tolerance() {
    let spine = ellipse(10.0, 6.0);
    let tube = tube_along(&spine, (0.4, 2.9), 1.5, "t").unwrap();
    let text = step::write(&tube, "tube").unwrap();
    let back = step::read_part(text.as_bytes(), "tube").unwrap();
    assert!(check::check(&back).is_empty(), "{:?}", check::check(&back));
    // The pipe is written as a bicubic within a tenth of the tolerance of it.
    assert_close(
        measure::volume(&back),
        measure::volume(&tube),
        1e-7,
        "volume",
    );
    assert_close(measure::area(&back), measure::area(&tube), 1e-7, "area");
}

#[test]
fn a_tube_about_a_spine_that_comes_back_near_itself_is_built_only_clear_of_itself() {
    // The Ω's legs pass about 0.36 apart near its pinch (the cubic through its points overshoots
    // the 0.6 they are drawn at), with the whole loop, some 28 long, between those points along
    // it; it bends no tighter than its bound, 0.54.
    let spine = omega(0.6);
    let Curve::BSpline(s) = &spine else {
        unreachable!("a spline")
    };
    let range = s.domain();
    let least = super::least_bend_radius(&spine, range, Vec3::Z).unwrap();
    assert!(least > 0.25, "{least}");
    // A tube of radius 0.25 bends well within the spine's curvature but meets itself across the
    // pinch: refused for that.
    let Err(Error::Unsupported(why)) = tube_along(&spine, range, 0.25, "t") else {
        panic!("built")
    };
    assert!(why.contains("comes back within twice"), "{why}");
    // One of radius 0.15 clears it, and holds the disc along the spine's length.
    let r = 0.15;
    let tube = tube_along(&spine, range, r, "t").unwrap();
    assert!(check::check(&tube).is_empty(), "{:?}", check::check(&tube));
    let len = length(&spine, range);
    assert_tube_volume(&tube, r, len);
}

/// An Ω in the plane z = 0: legs coming in from (∓12, −6), pinching to `gap` apart at the origin,
/// and a loop of radius 5 about (0, 6) between them; the cubic through points along it.
fn omega(gap: f64) -> Curve {
    let mut pts = vec![Point3::new(-12.0, -6.0, 0.0), Point3::new(-6.0, -3.0, 0.0)];
    pts.push(Point3::new(-0.5 * gap, 0.0, 0.0));
    let k = 16;
    for i in 0..=k {
        let a = -std::f64::consts::FRAC_PI_2 - 0.35 - (TAU - 0.7) * i as f64 / k as f64;
        pts.push(Point3::new(5.0 * a.cos(), 6.0 + 5.0 * a.sin(), 0.0));
    }
    pts.push(Point3::new(0.5 * gap, 0.0, 0.0));
    pts.push(Point3::new(6.0, -3.0, 0.0));
    pts.push(Point3::new(12.0, -6.0, 0.0));
    Curve::BSpline(BSpline::interpolate(&pts).unwrap())
}

#[test]
fn an_ellipses_least_bend_over_a_range_short_of_its_long_axis_is_at_the_ranges_end() {
    // The ellipse 10 × 2 bends to 2²/10 = 0.4 at the ends of its long axis, t = 0 and π, but over
    // t in [1, 2], about the end of its short axis, no tighter than at t = 1, where sin² t is
    // least: (100 sin² 1 + 4 cos² 1)^(3/2) / 20.
    let spine = ellipse(10.0, 2.0);
    let at = |t: f64| (100.0 * t.sin().powi(2) + 4.0 * t.cos().powi(2)).powf(1.5) / 20.0;
    let least = super::least_bend_radius(&spine, (1.0, 2.0), Vec3::Z).unwrap();
    assert!((least - at(1.0)).abs() <= 1e-12 * at(1.0), "{least}");
    // Each vertex the range holds counts: the long axis's end, and the short axis's.
    let least = super::least_bend_radius(&spine, (-0.5, 0.5), Vec3::Z).unwrap();
    assert!((least - 0.4).abs() <= 1e-15, "{least}");
    let least = super::least_bend_radius(&spine, (2.0, 3.0), Vec3::Z).unwrap();
    assert!((least - at(3.0)).abs() <= 1e-12 * at(3.0), "{least}");
    // A tube of radius 1, wider than the whole ellipse's least bend, is built over that range,
    // and holds the disc along its length.
    let (r, range) = (1.0, (1.0, 2.0));
    let tube = tube_along(&spine, range, r, "t").unwrap();
    assert!(check::check(&tube).is_empty(), "{:?}", check::check(&tube));
    assert_tube_volume(&tube, r, length(&spine, range));
}

#[test]
fn a_parabolas_least_bend_is_at_its_vertex_or_the_nearer_end() {
    // The quadratic through (−1, 1), (0, −1), (1, 1) is the parabola y = x²: its radius of
    // curvature (1 + 4x²)^(3/2) / 2 is least, 1/2, at its vertex x = 0, and over x in [1/2, 1],
    // the parameters [3/4, 1], √2 at x = 1/2.
    let p = |x: f64, y: f64| Vec3::new(x, y, 0.0);
    let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let spine =
        Curve::BSpline(BSpline::new(2, knots, vec![p(-1., 1.), p(0., -1.), p(1., 1.)]).unwrap());
    let least = super::least_bend_radius(&spine, (0.0, 1.0), Vec3::Z).unwrap();
    assert!((least - 0.5).abs() <= 1e-15, "{least}");
    let least = super::least_bend_radius(&spine, (0.75, 1.0), Vec3::Z).unwrap();
    assert!((least - 2f64.sqrt()).abs() <= 1e-14, "{least}");
}
