//! Tetrahedral meshing for skfemx, written from the literature (clean room:
//! no code of CGAL, TetGen, Gmsh or Netgen was consulted).
//!
//! * [`expansion`]: exact arithmetic on floating-point expansions
//!   (Shewchuk 1997, *Adaptive precision floating-point arithmetic and fast
//!   robust geometric predicates*).
//! * [`predicates`]: the orientation and power tests, a floating-point
//!   filter with an exact fallback, and the symbolic perturbation of the
//!   power test (Devillers and Teillaud 2011, *Perturbations for Delaunay and
//!   weighted Delaunay 3D triangulations*).
//! * [`triangulation`]: the regular (weighted Delaunay) triangulation, built
//!   incrementally (Bowyer 1981, Watson 1981), with a stochastic visibility
//!   walk (Devillers, Pion and Teillaud 2002) and biased randomized insertion
//!   order on a Hilbert curve (Amenta, Choi and Rote 2003; Skilling 2004).
//!
//! The results are deterministic: the same input gives the same
//! triangulation, cell for cell, on every run.

pub mod domain;
pub mod expansion;
pub mod hilbert;
pub mod optimize;
pub mod predicates;
pub mod protect;
pub mod refine;
pub mod size;
pub mod triangulation;

pub use triangulation::{Error, Inserted, State, Triangulation};
