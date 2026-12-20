//! The functions of [`crate::ctx::step`] against their namesakes here: the same result under a
//! context never canceled, and either that result or [`Error::Canceled`] under one canceled at
//! any poll.

use super::tests::{rounded_block, with_rounds_grown};
use super::{Import, Instance, Part, ReadOptions, read_with, twins, write_assembly};
use crate::{
    Error,
    ctx::{Ctx, Stage},
    math::{Frame, Transform, Vec3},
    primitive,
};

/// Whether two imports hold the same solids and report the same things about them, to the bit.
fn same(a: &Import, b: &Import) -> bool {
    a.brep == b.brep
        && a.rejected == b.rejected
        && a.placement_adjustments == b.placement_adjustments
        && a.healed == b.healed
        && a.tolerant == b.tolerant
        && a.crossed == b.crossed
        && a.turned_bounds == b.turned_bounds
        && a.bodies == b.bodies
        && a.face_colours == b.face_colours
}

/// An assembly of three distinct parts, one of them placed twice: four placed solids built from
/// three, so a read builds on several threads and places more solids than it builds.
fn assembly() -> Vec<u8> {
    let at = |x: f64| Frame::new(Vec3::new(x, 0.0, 0.0), Vec3::Z, Vec3::X).unwrap();
    let block = primitive::block(&at(0.0), Vec3::new(4.0, 3.0, 2.0), "block").unwrap();
    let cylinder = primitive::cylinder(&at(0.0), 1.5, 3.0, "cylinder").unwrap();
    let torus = primitive::torus(&at(0.0), 3.0, 1.0, "torus").unwrap();
    let parts = [
        Part::new("block", &block, None),
        Part::new("cylinder", &cylinder, Some([0.2, 0.4, 0.6])),
        Part::new("torus", &torus, None),
    ];
    let moved = |x: f64| Transform::translation(Vec3::new(x, 0.0, 0.0));
    let instances = [
        Instance::new("a", 0, moved(0.0)),
        Instance::new("b", 1, moved(10.0)),
        Instance::new("c", 2, moved(20.0)),
        Instance::new("d", 1, moved(30.0)),
    ];
    write_assembly("assembly", &parts, &instances)
        .unwrap()
        .into_bytes()
}

/// Files that exercise building several solids, healing over several rounds, healing that fails
/// and falls back to local tolerances, and fixtures read as they are.
fn files() -> Vec<(&'static str, Vec<u8>)> {
    let grown = |dr: f64| with_rounds_grown(&rounded_block(), dr).into_bytes();
    vec![
        ("assembly", assembly()),
        ("healed", grown(3e-5)),
        ("tolerant", grown(0.2)),
        (
            "zero-length-edge",
            include_bytes!("fixtures/zero-length-edge.step").to_vec(),
        ),
        (
            "revolution-band-windows",
            include_bytes!("fixtures/revolution-band-windows.step").to_vec(),
        ),
        (
            "still-line-three",
            include_bytes!("fixtures/still-line-three.step").to_vec(),
        ),
    ]
}

#[test]
fn a_read_under_a_context_never_canceled_is_the_plain_read() {
    for (name, text) in files() {
        let options = ReadOptions::default();
        let plain = read_with(&text, name, &options).unwrap();
        let ctx = Ctx::new();
        let watched = twins::read_with(&ctx, &text, name, &options).unwrap();
        assert!(same(&plain, &watched), "{name}");
        assert!(!ctx.is_canceled(), "{name}");
    }
}

#[test]
fn a_read_canceled_at_any_poll_is_canceled_or_the_plain_read() {
    for (name, text) in files() {
        let options = ReadOptions::default();
        let plain = read_with(&text, name, &options).unwrap();
        // Counts the polls of a whole read: a context that would cancel only past them all.
        let counting = Ctx::canceling_at(u64::MAX);
        twins::read_with(&counting, &text, name, &options).unwrap();
        let polls = counting.polls();
        assert!(polls >= 4, "{name}: {polls} polls");
        let mut canceled = 0;
        for n in 1..=polls + 1 {
            let ctx = Ctx::canceling_at(n);
            match twins::read_with(&ctx, &text, name, &options) {
                Err(Error::Canceled) => {
                    assert!(ctx.is_canceled(), "{name}, poll {n}");
                    canceled += 1;
                }
                Ok(read) => assert!(same(&plain, &read), "{name}, poll {n}"),
                Err(e) => panic!("{name}, poll {n}: {e}"),
            }
        }
        // Threads take solids in any order, so which polls fall where varies; but a cancel at
        // the first poll always cancels, and one past the last never does.
        assert!(canceled >= 1, "{name}");
        assert!(
            matches!(
                twins::read_with(&Ctx::canceling_at(1), &text, name, &options),
                Err(Error::Canceled)
            ),
            "{name}"
        );
    }
}

#[test]
fn healing_polls_within_a_solid() {
    // A single solid that heals over several rounds polls more than the four times a read polls
    // around a solid that needs none: parsing, taking the solid, after building, placing it.
    for (name, extra) in [("healed", 1), ("tolerant", 2)] {
        let text = files().into_iter().find(|f| f.0 == name).unwrap().1;
        let plain = read_with(&text, name, &ReadOptions::default()).unwrap();
        assert_eq!(plain.healed.len(), 1, "{name}");
        let counting = Ctx::canceling_at(u64::MAX);
        twins::read(&counting, &text, name).unwrap();
        assert!(
            counting.polls() >= 4 + extra,
            "{name}: {}",
            counting.polls()
        );
    }
}

#[test]
fn a_read_reports_its_stages_and_ends_with_every_placed_solid_checked() {
    let text = assembly();
    let ctx = Ctx::new();
    let read = super::read::read_in(&ctx, &text, "assembly", &ReadOptions::default()).unwrap();
    assert_eq!(read.bodies.len(), 4);
    let p = ctx.progress();
    assert_eq!((p.stage, p.done, p.total), (Stage::Checking, 4, Some(4)));
    assert_eq!(p.fraction(), Some(1.0));
    twins::read(&ctx, &text, "assembly").unwrap();
    assert_eq!(
        (ctx.progress().stage, ctx.progress().done),
        (Stage::Done, 1)
    );
}

#[test]
fn a_read_under_a_context_already_canceled_returns_at_once() {
    let ctx = Ctx::new();
    ctx.cancel();
    for (name, text) in files() {
        assert!(
            matches!(twins::read(&ctx, &text, name), Err(Error::Canceled)),
            "{name}"
        );
    }
    let text = assembly();
    assert!(matches!(
        twins::read_part(&ctx, &text, "part"),
        Err(Error::Canceled)
    ));
    assert!(matches!(
        twins::sew(&ctx, &text, 1e-3),
        Err(Error::Canceled)
    ));
}

#[test]
fn a_reset_lets_the_same_context_read_again() {
    let text = assembly();
    let mut ctx = Ctx::new();
    ctx.cancel();
    assert!(matches!(
        twins::read(&ctx, &text, "a"),
        Err(Error::Canceled)
    ));
    ctx.reset();
    let read = twins::read(&ctx, &text, "a").unwrap();
    assert_eq!(read.bodies.len(), 4);
}

#[test]
fn a_cancel_from_another_thread_stops_a_read_under_way() {
    let text = assembly();
    let ctx = Ctx::new();
    // A context canceled while a read runs on another thread, as an interface's would. A target
    // without threads refuses the spawn; the read then runs here, after the cancel.
    let read = || twins::read(&ctx, &text, "a");
    let result =
        std::thread::scope(
            |scope| match std::thread::Builder::new().spawn_scoped(scope, read) {
                Ok(reading) => {
                    ctx.cancel();
                    reading.join().unwrap()
                }
                Err(_) => {
                    ctx.cancel();
                    read()
                }
            },
        );
    match result {
        Err(Error::Canceled) => {}
        // The read may finish before the cancel lands; it is then the whole read.
        Ok(read) => assert_eq!(read.bodies.len(), 4),
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn a_write_canceled_at_any_poll_is_canceled_or_the_plain_write() {
    let text = assembly();
    let read = read_with(&text, "a", &ReadOptions::default()).unwrap();
    let plain = super::write(&read.brep, "out").unwrap();
    let counting = Ctx::canceling_at(u64::MAX);
    assert_eq!(twins::write(&counting, &read.brep, "out").unwrap(), plain);
    let polls = counting.polls();
    // A poll before the write, one before each solid, and one before each face.
    let solids = read.brep.solid_ids().count() as u64;
    let faces = read.brep.face_count() as u64;
    assert_eq!(polls, 1 + solids + faces);
    for n in 1..=polls + 1 {
        match twins::write(&Ctx::canceling_at(n), &read.brep, "out") {
            Err(Error::Canceled) => assert!(n <= polls, "poll {n}"),
            Ok(out) => assert_eq!(out, plain, "poll {n}"),
            Err(e) => panic!("poll {n}: {e}"),
        }
    }
}

#[test]
fn a_write_counts_every_face_it_writes() {
    let text = assembly();
    let read = read_with(&text, "a", &ReadOptions::default()).unwrap();
    let faces = read.brep.face_count() as u32;
    let ctx = Ctx::new();
    let options = super::WriteOptions::default();
    let (written, order) = super::write::faces_with(&ctx, &read.brep, "out", &options).unwrap();
    assert_eq!(order.len() as u32, faces);
    assert_eq!(
        written,
        super::write_with(&read.brep, "out", &options).unwrap()
    );
    let p = ctx.progress();
    assert_eq!(
        (p.stage, p.done, p.total),
        (Stage::Writing, faces, Some(faces))
    );
    // An assembly writes each part once, however often it is placed.
    let block = primitive::block(&Frame::WORLD, Vec3::new(1.0, 2.0, 3.0), "b").unwrap();
    let parts = [Part::new("b", &block, None)];
    let moved = |x: f64| Transform::translation(Vec3::new(x, 0.0, 0.0));
    let instances = [
        Instance::new("one", 0, moved(0.0)),
        Instance::new("two", 0, moved(5.0)),
    ];
    let ctx = Ctx::new();
    super::write::assembly(&ctx, "pair", &parts, &instances, &options).unwrap();
    assert_eq!((ctx.progress().done, ctx.progress().total), (6, Some(6)));
    twins::write_assembly(&ctx, "pair", &parts, &instances).unwrap();
    assert_eq!(ctx.progress().stage, Stage::Done);
}
