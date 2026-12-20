//! Sheets: open shells of faces with no solid behind them (doc/design.md, "Sheets"). A sheet is
//! made from faces of a solid, turned to face the other way, checked by [`crate::check::check_sheet`]
//! and offset, or thickened into a solid.

mod copy;
mod fill;
mod near;
mod slab;
mod swept;
mod thicken;

pub use copy::{flipped, from_faces, from_faces_of};
pub use fill::fill;
pub use swept::{extrude, revolve};
pub(crate) use thicken::twins;
pub use thicken::{Corners, offset, thicken};

#[cfg(test)]
mod tests;
