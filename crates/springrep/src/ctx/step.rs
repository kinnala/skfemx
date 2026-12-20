//! The functions of [`crate::step`], with a [`Ctx`](super::Ctx) first.
//!
//! A read reports [`Stage::Reading`](super::Stage::Reading) while it parses the file,
//! [`Stage::Building`](super::Stage::Building) for each distinct solid, polling within each
//! solid's healing rounds too, and [`Stage::Checking`](super::Stage::Checking) for each placed
//! solid. A write reports [`Stage::Writing`](super::Stage::Writing), counting faces.

pub use crate::step::twins::*;
