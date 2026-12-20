//! The kernel's hashed maps and sets: the standard library's, hashed with fixed keys.
//!
//! The standard maps draw fresh random keys for their hasher in each process, and so take their
//! entries in another order in each process. Wherever a pass over a map reaches a result, in which
//! entity is built first, which of two equal candidates wins or the order a sum is added in, that
//! result would then change from one run of the same program on the same input to the next. These
//! maps hash with the same keys every time, so the order of a pass over one depends only on what
//! was put in it and in what order: the same input gives the same output, to the byte, in every
//! run. The hash is the standard one, SipHash-1-3, with its keys zero, so lookups cost what they
//! did. `clippy.toml` refuses the standard maps elsewhere.

use std::hash::{BuildHasherDefault, DefaultHasher};

/// The hasher every [`HashMap`] and [`HashSet`] of the kernel builds: SipHash-1-3, keyed the same in
/// every process.
pub(crate) type Fixed = BuildHasherDefault<DefaultHasher>;

/// [`std::collections::HashMap`] with [`Fixed`] keys.
#[allow(clippy::disallowed_types)]
pub(crate) type HashMap<K, V> = std::collections::HashMap<K, V, Fixed>;

/// [`std::collections::HashSet`] with [`Fixed`] keys.
#[allow(clippy::disallowed_types)]
pub(crate) type HashSet<K> = std::collections::HashSet<K, Fixed>;
