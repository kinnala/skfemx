//! The functions of [`crate::blend`], with a [`Ctx`](super::Ctx) first, each marking its context
//! done when it returns.
//!
//! Every blend reports [`Stage::Blending`](super::Stage::Blending) and checks for a cancel as it
//! goes, within its rolling-ball fits and the booleans it runs; where it takes a path in closed
//! form or sews its faces straight in, it checks before it starts.

pub use crate::blend::twins::*;
