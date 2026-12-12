//! skfemx's own sparse direct solvers: multifrontal supernodal Cholesky and
//! multifrontal LU with threshold partial pivoting and delayed pivots, on a
//! shared symbolic analysis (nested dissection / AMD race, relaxed supernodes).

pub mod amd;
pub mod cholesky;
pub mod kernels;
pub mod lu;
pub mod symbolic;
pub mod tree;

pub use cholesky::CholFactor;
pub use lu::LuFactor;
pub use symbolic::Symbolic;
