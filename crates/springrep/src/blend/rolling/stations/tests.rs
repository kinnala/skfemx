use super::*;
use crate::{
    blend::{EdgeName, FilletOptions, FilletSection, Law, Radius, fillet_with},
    boolean::{difference, union},
    check::check,
    math::{Frame, Vec2, Vec3},
    measure, mesh,
    pick::{edges_named, faces_named},
    primitive::{block, cylinder},
    profile::{NamedSegment, Profile},
    step,
    sweep::extrude,
    topo::EdgeId,
};
use std::f64::consts::{FRAC_PI_2, PI, SQRT_2};

fn stock(height: f64) -> Brep {
    let at = |x, y, z| Frame::WORLD.translated(Vec3::new(x, y, z));
    block(&at(-40., -40., 0.), Vec3::new(80., 80., height), "b").unwrap()
}

fn rounded_prism() -> Brep {
    let mut rim = Vec::new();
    for (j, d) in [
        Vec2::new(1., 0.),
        Vec2::new(0., 1.),
        Vec2::new(-1., 0.),
        Vec2::new(0., -1.),
    ]
    .into_iter()
    .enumerate()
    {
        let n = Vec2::new(d.y, -d.x);
        rim.push(NamedSegment::line(
            n * 25. - d * 21.,
            n * 25. + d * 21.,
            "side",
        ));
        rim.push(NamedSegment::arc(
            (n + d) * 21.,
            4.,
            (j as f64 - 1.) * FRAC_PI_2,
            FRAC_PI_2,
            "arc",
        ));
    }
    extrude(
        &Profile::outline(rim),
        &Frame::WORLD.translated(Vec3::Z * 6.),
        11.,
        "p",
    )
    .unwrap()
}
fn pocket() -> Brep {
    difference(&stock(16.), &rounded_prism()).unwrap()
}

fn rim(b: &Brep, side: &str) -> Vec<EdgeId> {
    edges_named(
        b,
        &EdgeName {
            a: "p.start",
            b: side,
            exact: true,
        },
    )
    .unwrap()
}

const DIR: [Vec3; 4] = [
    Vec3::X,
    Vec3::Y,
    Vec3::new(-1., 0., 0.),
    Vec3::new(0., -1., 0.),
];

fn stations(r: f64) -> Vec<(Point3, f64)> {
    DIR.into_iter()
        .flat_map(|d| {
            let m = d.cross(Vec3::Z) * 25. + Vec3::Z * 6.;
            [(m - d * 21., r), (m, r + 2.), (m + d * 21., r)]
        })
        .collect()
}

fn round(b: &Brep, e: EdgeId, points: &[(Point3, f64)]) -> Result<Brep> {
    fillet_with(
        b,
        Edges::Ids(&[e]),
        Radius::Piecewise { stations: points },
        &FilletOptions::default(),
        "f",
    )
}

fn valid(b: &Brep, want: f64) {
    let issues = check(b);
    assert!(issues.is_empty(), "{issues:?}");
    let got = measure::volume(b);
    assert!((got - want).abs() < 1e-7, "{got} vs {want}");
}

#[test]
fn a_boss_foot_rounds_outward_but_its_top_rounds_inward() {
    let b = union(&stock(6.), &rounded_prism()).unwrap();
    let pick = |a| {
        edges_named(
            &b,
            &EdgeName {
                a,
                b: "p.arc",
                exact: true,
            },
        )
        .unwrap()[0]
    };
    let base = pick("b.end");
    let top = pick("p.end");
    let original = 6400. * 6. + 11. * (2500. - 16. * (4. - PI));
    // The swept area is a square less a quadrant. Its first moment
    // about the wall adds to the radius-4 term outside, subtracts inside.
    let change = |r: f64, sign: f64| {
        let straight = 168. * (r * r + r * (r + 2.) + (r + 2.).powi(2)) / 3.;
        let moment = r.powi(3) * (5. / 6. - PI / 4.);
        (straight + 2. * PI * 4. * r * r) * (1. - PI / 4.) + sign * 2. * PI * moment
    };
    valid(
        &round(&b, base, &stations(5.)).unwrap(),
        original + change(5., 1.),
    );
    let raised = |r| {
        stations(r)
            .into_iter()
            .map(|(p, r)| (p + Vec3::Z * 11., r))
            .collect::<Vec<_>>()
    };
    valid(
        &round(&b, top, &raised(3.)).unwrap(),
        original - change(3., -1.),
    );
    assert!(matches!(
        round(&b, top, &raised(5.)),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn a_round_pocket_has_one_constant_law_around_its_seam() {
    let cut = cylinder(&Frame::WORLD.translated(Vec3::Z * 6.), 10., 11., "p").unwrap();
    let b = difference(&stock(16.), &cut).unwrap();
    let points = [Vec3::X, Vec3::Y].map(|d| (d * 10. + Vec3::Z * 6., 3.));
    let out = round(&b, rim(&b, "p.side")[0], &points).unwrap();
    let added = 2. * PI * (10. * 9. * (1. - PI / 4.) - 27. * (5. / 6. - PI / 4.));
    valid(&out, 6400. * 16. - 1000. * PI + added);
}

#[test]
fn strips_share_their_arcs_with_spheres_and_tori() {
    let b = pocket();
    for (r, want) in [
        (4., 82296. - 3608. * PI / 3.),
        // Four straight sides, integral of r² = 4·42·(9+15+25)/3.
        // The four corners sweep one turn of the R3 section about the R4 axis.
        (
            3.,
            78040. - 160. * PI + 2744. * (1. - PI / 4.) + 4.5 * PI * (6. - PI),
        ),
    ] {
        let out = round(&b, rim(&b, "p.arc")[0], &stations(r)).unwrap();
        valid(&out, want);
        let faces = faces_named(&out, "f.round");
        assert_eq!(faces.len(), 12);
        let mut strips = 0;
        for &f in &faces {
            match &out.face(f).surface {
                Surface::Nurbs(n) => {
                    assert_eq!(n.counts(), (3, 2));
                    strips += 1;
                }
                Surface::Sphere(_) if r == 4. => {}
                Surface::Torus(_) if r == 3. => {}
                _ => panic!("unexpected corner geometry"),
            }
        }
        assert_eq!(strips, 8);
        let tris = mesh::tessellate(
            &out,
            &mesh::MeshOptions {
                linear: 0.01,
                angular: 0.2,
            },
        )
        .unwrap();
        assert!(mesh::report(&out, &tris, out.solid_ids().next().unwrap()).watertight());
        valid(
            &step::read_part(step::write(&out, "p").unwrap().as_bytes(), "p").unwrap(),
            want,
        );
        if r == 4. {
            // Area of the eight strips by midpoint quadrature over section angle.
            let h = FRAC_PI_2 / 32768.;
            let integral = h
                * (0..32768)
                    .map(|i| {
                        let a = (i as f64 + 0.5) * h;
                        (1. + (2. / 21. * (1. - a.sin() - a.cos())).powi(2)).sqrt()
                    })
                    .sum::<f64>();
            assert!((measure::area(&out) - (17920. + 64. * PI + 840. * integral)).abs() < 1e-7);
            let mut jumps = [0; 2];
            for e in out.edge_ids() {
                let [a, b] = out.edge_uses(e) else { continue };
                let fs = [*a, *b].map(|c| out.coedge_face(c));
                if !fs.iter().all(|f| faces.contains(f)) {
                    continue;
                }
                let x = out.edge(e);
                let p = x
                    .curve
                    .as_ref()
                    .unwrap()
                    .eval((x.range.0 + x.range.1) * 0.5);
                let [m, n] = fs.map(|f| {
                    let s = &out.face(f).surface;
                    let uv = s.project(p);
                    s.normal(uv.x, uv.y)
                });
                let peak = fs
                    .iter()
                    .all(|&f| matches!(out.face(f).surface, Surface::Nurbs(_)));
                let want = ((SQRT_2 - 1.) * 2. / 21.).atan() * if peak { 2. } else { 1. };
                let angle = m.cross(n).norm().asin();
                assert!((angle - want).abs() < 1e-7, "{angle} vs {want}");
                jumps[usize::from(peak)] += 1;
            }
            assert_eq!(jumps, [8, 4]);
        }
    }
}

#[test]
fn unequal_peaks_follow_the_points_across_the_seam() {
    let mut b = pocket();
    let mut points = stations(4.);
    points[1].0.x = -7.;
    for i in 0..4 {
        points[i * 3 + 1].1 = 4.5 + i as f64 * 0.5;
    }
    let mut probes = Vec::new();
    for (d, side) in DIR.into_iter().zip(points.as_chunks::<3>().0) {
        for pair in side.windows(2) {
            for t in [0.25, 0.75, 1.] {
                let p = pair[0].0 * (1. - t) + pair[1].0 * t;
                let r = pair[0].1 * (1. - t) + pair[1].1 * t;
                probes.push(p + (Vec3::Z - d.cross(Vec3::Z)) * (r * (1. - 1. / SQRT_2)));
            }
        }
    }
    for split in [false, true] {
        let e = rim(&b, "p.side")[0];
        if split {
            let (a, z) = b.edge(e).range;
            b.split_edge(e, a + 0.2 * (z - a));
            points.reverse();
            points.rotate_left(5);
        }
        let seed = if split {
            // Start the traversal at the added vertex, inside a linear interval.
            let candidates = Edges::Ids(&rim(&b, "p.side")).selected(&b).unwrap();
            candidates
                .iter()
                .find(|pk| {
                    let p = b.vertex(b.coedge_start(pk.coedges[0])).point;
                    points.iter().all(|&(q, _)| q.dist(p) > tol::LINEAR)
                })
                .unwrap()
                .edge
        } else {
            e
        };
        let out = round(&b, seed, &points).unwrap();
        valid(&out, 81673. - 12563. * PI / 12.);
        // The off-center south peak rises 0.5 in 14 and falls 0.5 in 28.
        let peak = Vec3::new(-7., -25., 6.) + (Vec3::Y + Vec3::Z) * (4.5 * (1. - 1. / SQRT_2));
        let normals: Vec<_> = faces_named(&out, "f.round")
            .into_iter()
            .filter_map(|f| {
                let s = &out.face(f).surface;
                let uv = s.project(peak);
                (s.eval(uv.x, uv.y).dist(peak) < tol::LINEAR).then(|| s.normal(uv.x, uv.y))
            })
            .collect();
        assert_eq!(normals.len(), 2);
        let tilt = |length: f64| ((SQRT_2 - 1.) * 0.5 / length).atan();
        let jump = normals[0].cross(normals[1]).norm().asin();
        assert!((jump - tilt(14.) - tilt(28.)).abs() < 1e-7);
        for &p in &probes {
            assert!(
                faces_named(&out, "f.round").into_iter().any(|f| {
                    let s = &out.face(f).surface;
                    let uv = s.project(p);
                    s.eval(uv.x, uv.y).dist(p) < tol::LINEAR
                }),
                "{p:?}"
            );
        }
    }
}

#[test]
fn square_sections_do_not_run_on_to_oblique_ends() {
    let profile = Profile::polygon(
        &[
            Vec2::new(0., 0.),
            Vec2::new(10., 0.),
            Vec2::new(8., 10.),
            Vec2::new(0., 10.),
        ],
        &["side", "end", "top", "left"],
    );
    let b = extrude(&profile, &Frame::WORLD, 10., "p").unwrap();
    let e = rim(&b, "p.side")[0];
    let points = [(Vec3::ZERO, 1.), (Vec3::X * 10., 2.)];
    assert!(matches!(round(&b, e, &points), Err(Error::Unsupported(_))));
}

#[test]
fn an_open_edge_has_normal_sections_even_when_convex() {
    let b = block(&Frame::WORLD, Vec3::new(10., 10., 10.), "b").unwrap();
    let e = b.edge_ids().next().unwrap();
    let x = b.edge(e);
    let (a, z) = (b.vertex(x.start).point, b.vertex(x.end).point);
    let m = (a + z) * 0.5;
    // The removed section is a square less a quarter disk.
    let want = 1000. - 10. * (1. - PI / 4.) * 13. / 3.;
    valid(&round(&b, e, &[(z, 3.), (a, 1.)]).unwrap(), want);
    valid(&round(&b, e, &[(m, 3.), (a, 1.), (z, 1.)]).unwrap(), want);
    for points in [
        vec![(m, 3.), (a, 1.)],
        vec![(a, 1.), (a, 2.), (z, 1.)],
        vec![(a, 1.), (m, 0.), (z, 1.)],
        vec![(a, 1.), (z, f64::NAN)],
        vec![(a, 1.), (z, 1.), (m + Vec3::new(1., 1., 1.), 2.)],
        vec![
            (a, 1.),
            (z, 1.),
            (m, 2.),
            (m + (z - a) * (0.01 * tol::LINEAR), 2.),
        ],
    ] {
        assert!(matches!(round(&b, e, &points), Err(Error::InvalidInput(_))));
    }
}

#[test]
fn corner_limit_precedes_the_refusal_of_variation_on_arcs() {
    let b = pocket();
    let e = rim(&b, "p.arc")[0];
    let x = b.edge(e);
    let mid = x
        .curve
        .as_ref()
        .unwrap()
        .eval((x.range.0 + x.range.1) * 0.5);
    let mut points = stations(4.);
    points.push((mid, 4.5));
    assert!(matches!(round(&b, e, &points), Err(Error::InvalidInput(_))));
    points.last_mut().unwrap().1 = 3.;
    assert!(matches!(round(&b, e, &points), Err(Error::Unsupported(_))));
    points.pop();
    points.push((points[0].0 + Vec3::X * (tol::LINEAR / 2.), 4.));
    round(&b, e, &points).unwrap();
    for (options, setting) in [
        (FilletOptions::default().law(Law::Cubic), "law"),
        (
            FilletOptions::default().section(FilletSection::CurvatureContinuous { center: 0.5 }),
            "section",
        ),
        (FilletOptions::default().keep(vec![mid]), "keep"),
    ] {
        let result = fillet_with(
            &b,
            Edges::Ids(&[e]),
            Radius::Piecewise { stations: &points },
            &options,
            "f",
        );
        assert!(matches!(result,Err(Error::Unsupported(s)) if s.contains(setting)));
    }
}

#[test]
fn a_peak_above_the_wall_is_invalid() {
    let b = pocket();
    let mut points = stations(4.);
    points[1].1 = 11.;
    assert!(matches!(
        round(&b, rim(&b, "p.side")[0], &points),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn distinct_locations_cannot_share_a_station() {
    let gap = tol::LINEAR / 4.;
    assert!(matches!(
        StationLaw::ordered(vec![(gap, 1.), (10. - gap, 2.)], 10., true),
        Err(Error::InvalidInput(_))
    ));
    // Two projected locations at the same point, as at a self-contact.
    let b = pocket();
    let e = rim(&b, "p.side")[0];
    let picked = Edges::Ids(&[e]).selected(&b).unwrap();
    let (mut links, _) = chain(&b, &picked).unwrap();
    let x = b.edge(e);
    let mid = x
        .curve
        .as_ref()
        .unwrap()
        .eval((x.range.0 + x.range.1) * 0.5);
    links.push(Link {
        s0: links[0].len,
        ..links[0]
    });
    assert!(
        matches!(StationLaw::new(&Ctx::NONE,&b,&links,true,&[(mid,2.),(b.vertex(x.start).point,1.)]),Err(Error::InvalidInput(s)) if s.contains("ambiguous"))
    );
}
