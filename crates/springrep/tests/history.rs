//! What an operation gives does not depend on what ran before it on the same solids.
//!
//! The kernel keeps what it works out about a solid in the memos of its faces and of the solid
//! itself: traces of where two faces' surfaces meet, faces' domains for rays, the checker's record
//! of a solid it found sound, faces' integrals. A result must come out the same to the byte
//! whether those were filled by earlier operations, in any order, on any thread, or are empty.
//! One process cannot show that alone, so each operation is also run alone in a child process,
//! on solids made afresh there, and every run in this process is held to what it gave.

use springrep::{
    Result, blend, boolean, check,
    distance::{self, Selection},
    edit,
    geom::{BSpline, Curve},
    math::{Frame, Point3, Vec2, Vec3},
    measure, primitive,
    profile::Profile,
    rays::Rays,
    step, sweep,
    topo::Brep,
};

/// A hand-written LCG, so every run draws the same numbers.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        self.next() as f64 / (1u64 << 53) as f64
    }

    /// `0..n` in an order of its own.
    fn shuffled(&mut self, n: usize) -> Vec<usize> {
        let mut out: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (self.next() % (i as u64 + 1)) as usize;
            out.swap(i, j);
        }
        out
    }
}

/// The frame of the world's axes moved to `(x, y, z)`.
fn at(x: f64, y: f64, z: f64) -> Frame {
    Frame::new(Vec3::new(x, y, z), Vec3::Z, Vec3::X).unwrap()
}

/// The solids every operation is run on: a disc swept along a spline and a tilted slab across
/// it, whose surfaces meet where only a trace finds them; a cylinder and a torus off its axis,
/// likewise; a block; and two blocks passing through each other, one arena of two solids.
struct Solids {
    tube: Brep,
    slab: Brep,
    can: Brep,
    ring: Brep,
    block: Brep,
    pair: Brep,
}

impl Solids {
    fn new() -> Solids {
        let mut lcg = Lcg(1);
        let mut ctrl = vec![Vec3::ZERO, Vec3::new(0.0, 0.0, 1.5 + lcg.unit())];
        while ctrl.len() < 5 {
            let l = ctrl[ctrl.len() - 1];
            ctrl.push(l + Vec3::new(lcg.unit() - 0.5, lcg.unit() - 0.5, 1.5 + lcg.unit()));
        }
        let knots = vec![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0];
        let path = Curve::BSpline(BSpline::new(3, knots, ctrl).unwrap());
        let disc = Profile::circle(Vec2::ZERO, 0.3 + 0.2 * lcg.unit());
        let twist = 2.0 * lcg.unit() - 1.0;
        let tube =
            sweep::along_curve(&disc, &Frame::WORLD, &path, (0.0, 1.0), twist, "tube").unwrap();
        let d = Vec3::new(0.3 * (lcg.unit() - 0.5), 0.3 * (lcg.unit() - 0.5), 1.0)
            .unit()
            .unwrap();
        let x = Vec3::Y.cross(d).unit().unwrap();
        let frame = Frame::new(Vec3::new(-3.0, -3.0, 1.5 + lcg.unit()), d, x).unwrap();
        let slab = primitive::block(&frame, Vec3::new(6.0, 6.0, 6.0), "slab").unwrap();
        let can = primitive::cylinder(&at(0.0, 0.0, -5.0), 3.0, 10.0, "can").unwrap();
        let ring = primitive::torus(&at(1.0, 0.5, 0.0), 3.0, 1.0, "ring").unwrap();
        let block = primitive::block(&at(0.0, 0.0, 0.0), Vec3::new(10.0, 8.0, 6.0), "b").unwrap();
        let mut pair =
            primitive::block(&at(20.0, 0.0, 0.0), Vec3::new(4.0, 4.0, 4.0), "p").unwrap();
        pair.append(&primitive::block(&at(22.0, 2.0, 2.0), Vec3::new(4.0, 4.0, 4.0), "q").unwrap());
        Solids {
            tube,
            slab,
            can,
            ring,
            block,
            pair,
        }
    }
}

/// A solid as bytes: its STEP file, then its volume and area to the last bit.
fn solid(b: Result<Brep>) -> String {
    match b.and_then(|b| Ok((step::write(&b, "r")?, b))) {
        Ok((text, b)) => format!(
            "{text}\n{:?} {:?}",
            measure::volume(&b).to_bits(),
            measure::area(&b).to_bits()
        ),
        Err(e) => format!("error: {e}"),
    }
}

/// Points spread through the box from `lo` to `hi`, by a generator seeded with `seed`.
fn spread(lo: Point3, hi: Point3, n: usize, seed: u64) -> Vec<Point3> {
    let mut lcg = Lcg(seed);
    (0..n)
        .map(|_| {
            Point3::new(
                lo.x + (hi.x - lo.x) * lcg.unit(),
                lo.y + (hi.y - lo.y) * lcg.unit(),
                lo.z + (hi.z - lo.z) * lcg.unit(),
            )
        })
        .collect()
}

/// Where points through `b`'s box lie, and where rays from them along a few directions cross it.
fn rays(b: &Brep, seed: u64) -> String {
    let Ok(rays) = Rays::new(b) else {
        return "no rays".into();
    };
    let bb = measure::bbox(b);
    let pad = Vec3::new(0.5, 0.5, 0.5);
    let mut out = String::new();
    for p in spread(bb.min - pad, bb.max + pad, 40, seed) {
        out += &format!("{:?}", rays.side(p));
        for d in [Vec3::X, Vec3::new(0.3, -0.5, 0.8).unit().unwrap()] {
            out += &format!(
                " {:?}",
                rays.cast(p, d, (0.0, 100.0)).map_err(|e| e.to_string())
            );
        }
        out += "\n";
    }
    out
}

/// What an operation gives, as bytes to compare to the last bit.
type Op = fn(&Solids) -> String;

/// Every operation, by name: booleans in either order and again, blends, offsets, checks,
/// measures, rays, a distance and STEP.
fn ops() -> Vec<(&'static str, Op)> {
    vec![
        ("tube ∪ slab", |s| solid(boolean::union(&s.tube, &s.slab))),
        ("tube ∩ slab", |s| {
            solid(boolean::intersection(&s.tube, &s.slab))
        }),
        ("tube − slab", |s| {
            solid(boolean::difference(&s.tube, &s.slab))
        }),
        ("slab − tube", |s| {
            solid(boolean::difference(&s.slab, &s.tube))
        }),
        ("slab ∪ tube", |s| solid(boolean::union(&s.slab, &s.tube))),
        ("tube ∪ slab, again", |s| {
            solid(boolean::union(&s.tube, &s.slab))
        }),
        ("can ∪ ring", |s| solid(boolean::union(&s.can, &s.ring))),
        ("ring ∪ can", |s| solid(boolean::union(&s.ring, &s.can))),
        ("can − ring", |s| {
            solid(boolean::difference(&s.can, &s.ring))
        }),
        ("ring ∩ can", |s| {
            solid(boolean::intersection(&s.ring, &s.can))
        }),
        ("block filleted", |s| {
            let pairs = [("b.end", "b.u_max"), ("b.end", "b.v_max")];
            solid(blend::fillet(&s.block, &pairs, 1.5, "f"))
        }),
        ("block chamfered", |s| {
            solid(blend::chamfer(
                &s.block,
                &[("b.start", "b.u_min")],
                1.0,
                "c",
            ))
        }),
        ("can grown", |s| solid(edit::offset(&s.can, 0.5, "o"))),
        ("block shrunk", |s| solid(edit::offset(&s.block, -0.5, "o"))),
        ("tube checked", |s| format!("{:?}", check::check(&s.tube))),
        ("pair checked", |s| format!("{:?}", check::check(&s.pair))),
        ("pair checked each", |s| {
            format!("{:?}", check::check_each(&s.pair))
        }),
        ("ring checked", |s| format!("{:?}", check::check(&s.ring))),
        ("tube measured", |s| {
            format!("{:?}", measure::mass_properties(&s.tube))
        }),
        ("ring measured", |s| {
            format!("{:?}", measure::mass_properties(&s.ring))
        }),
        ("tube's rays", |s| rays(&s.tube, 7)),
        ("ring's rays", |s| rays(&s.ring, 8)),
        ("pair's rays", |s| rays(&s.pair, 9)),
        ("tube to can", |s| {
            let (a, b) = (&s.tube, &s.can);
            format!(
                "{:?}",
                distance::closest(a, &Selection::body(a), b, &Selection::body(b))
            )
        }),
        ("tube through STEP", |s| {
            let read = step::write(&s.tube, "t").and_then(|t| step::read(t.as_bytes(), "t"));
            solid(read.map(|r| r.brep))
        }),
    ]
}

/// Where a child process puts what it gave, between these lines.
const BEGIN: &str = "<<< springrep history: begin >>>";
const END: &str = "<<< springrep history: end >>>";

/// Set in a child process to the operation it runs alone; the test then prints what it gave and
/// stops.
const CHILD: &str = "SPRINGREP_HISTORY_CHILD";

/// Where this process is a child: runs the operation it was asked for alone, on solids made
/// afresh, prints what it gave and says so.
fn child() -> bool {
    let Ok(name) = std::env::var(CHILD) else {
        return false;
    };
    let (_, op) = ops().into_iter().find(|(n, _)| *n == name).unwrap();
    println!("{BEGIN}\n{}\n{END}", op(&Solids::new()));
    true
}

/// What each operation gives run alone on solids made afresh: each in a child process of its own
/// where processes can be run, and in this process on solids made for it alone where they cannot.
fn alone(test: &str) -> Vec<String> {
    #[cfg(not(target_family = "wasm"))]
    {
        let exe = std::env::current_exe().unwrap();
        let children: Vec<_> = ops()
            .into_iter()
            .map(|(name, _)| {
                let child = std::process::Command::new(&exe)
                    .args(["--exact", test, "--nocapture", "--test-threads=1"])
                    .env(CHILD, name)
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped())
                    .spawn()
                    .unwrap();
                (name, child)
            })
            .collect();
        children
            .into_iter()
            .map(|(name, child)| {
                let out = child.wait_with_output().unwrap();
                assert!(out.status.success(), "{name}: {out:?}");
                let stdout = String::from_utf8(out.stdout).unwrap();
                stdout
                    .split_once(&format!("{BEGIN}\n"))
                    .and_then(|(_, rest)| rest.split_once(&format!("\n{END}")))
                    .map(|(got, _)| got.to_string())
                    .unwrap_or_else(|| panic!("{name} printed no result: {stdout}"))
            })
            .collect()
    }
    // A WebAssembly host runs no other process.
    #[cfg(target_family = "wasm")]
    {
        let _ = test;
        ops()
            .into_iter()
            .map(|(_, op)| op(&Solids::new()))
            .collect()
    }
}

#[test]
fn every_operation_gives_what_it_gives_alone_whatever_ran_before_it() {
    const TEST: &str = "every_operation_gives_what_it_gives_alone_whatever_ran_before_it";
    if child() {
        return;
    }
    let want = alone(TEST);
    let ops = ops();
    // The solids are shared by every run, so each order finds what all before it kept.
    let solids = Solids::new();
    let mut lcg = Lcg(0x0415_70e7);
    let mut orders: Vec<Vec<usize>> =
        vec![(0..ops.len()).collect(), (0..ops.len()).rev().collect()];
    orders.extend((0..3).map(|_| lcg.shuffled(ops.len())));
    for (k, order) in orders.iter().enumerate() {
        for &i in order {
            let (name, op) = ops[i];
            assert!(
                op(&solids) == want[i],
                "{name}, in order {k}, differs from its run alone"
            );
        }
    }
}

#[test]
fn operations_on_several_threads_at_once_give_what_each_gives_alone() {
    const TEST: &str = "operations_on_several_threads_at_once_give_what_each_gives_alone";
    if child() {
        return;
    }
    let want = alone(TEST);
    let ops = ops();
    // A WebAssembly host may run no other thread.
    if cfg!(target_family = "wasm") {
        return;
    }
    let solids = Solids::new();
    let mut lcg = Lcg(0x0007_4ead);
    let orders: Vec<Vec<usize>> = (0..4).map(|_| lcg.shuffled(ops.len())).collect();
    std::thread::scope(|s| {
        for (k, order) in orders.iter().enumerate() {
            let (ops, want, solids) = (&ops, &want, &solids);
            s.spawn(move || {
                for &i in order {
                    let (name, op) = ops[i];
                    assert!(
                        op(solids) == want[i],
                        "{name}, on thread {k}, differs from its run alone"
                    );
                }
            });
        }
    });
}
