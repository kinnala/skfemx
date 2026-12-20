//! Operations a caller can cancel and watch.
//!
//! Each module here has every function of the module of the same name at the crate root, with a
//! [`Ctx`] first, each returning a [`Result`](crate::Result), and marks its context
//! [`Stage::Done`] when it returns. Reading and writing STEP poll as they go and report their
//! stages; every other function polls before it starts, and is to poll as it goes as its
//! operation takes the context. A caller makes a context,
//! gives a clone of it to the thread that runs an operation, and keeps one to cancel the
//! operation or read how far it has got:
//!
//! ```no_run
//! use springrep::ctx::{Ctx, step};
//!
//! # fn draw_bar(_: springrep::ctx::Stage, _: Option<f64>) {}
//! # let text: Vec<u8> = Vec::new();
//! let ctx = Ctx::new();
//! let worker = ctx.clone();
//! let run = std::thread::spawn(move || step::read(&worker, &text, "part"));
//!
//! // On the interface's thread, once a frame:
//! let p = ctx.progress();
//! draw_bar(p.stage, p.fraction());
//! # let cancel_clicked = true;
//! if cancel_clicked {
//!     ctx.cancel(); // the read returns Err(Error::Canceled) at its next poll
//! }
//! # let _ = run.join();
//! ```
//!
//! The functions at the crate root run under [`Ctx::NONE`], which is never canceled. An
//! operation's result never depends on its context: under one that is never canceled, every
//! function here returns exactly what its namesake at the crate root does.

pub mod blend;
pub mod boolean;
pub mod check;
pub mod codec;
mod context;
pub mod distance;
pub mod draw;
pub mod edit;
pub mod loft;
pub mod measure;
pub mod mesh;
pub mod overlap;
pub mod pick;
pub mod primitive;
pub mod probe;
pub mod sew;
pub mod sheet;
pub mod step;
pub mod sweep;
pub mod tol;

pub use context::{Ctx, Progress, Stage};

#[cfg(test)]
mod tests;
