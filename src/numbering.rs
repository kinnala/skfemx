//! Numbering of shared mesh entities (facets, edges) by sorting.
//!
//! Every element contributes one *slot* per local entity, `slot = e * nloc + l`,
//! whose key is the sorted vertex tuple.  An entity is numbered in the order
//! of its first slot, which is exactly the numbering of the classical
//! hash-map sweep over elements (kept as `reference_numbering` in the tests),
//! so DOF and facet numbering do not depend on how this is computed.
//!
//! The slots are bucketed by their smallest vertex (counting sort), each
//! bucket is sorted by `(key, slot)`, and ids are then handed out by a prefix
//! sum over "first slot of its key" flags.  All steps are data-parallel with
//! the `parallel` feature, and the output does not depend on the thread count:
//! the arbitrary order of slots within a bucket after the parallel scatter is
//! removed by the sort.

use crate::mesh::NONE;

#[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
use rayon::prelude::*;

/// Below this many slots everything runs serially: spawning tasks costs
/// more than the whole numbering of a small (e.g. 2D, few thousand DOF) mesh.
const PAR_MIN_SLOTS: usize = 1 << 16;
/// Slots (or vertices) handled by one task in the data-parallel loops.
const CHUNK: usize = 1 << 14;
/// Marks the last slot of a key group that has more than one slot.
const LAST: usize = 1 << (usize::BITS - 1);

/// Sort the first `n <= 4` entries with a sorting network (much cheaper than
/// the general sort for these tiny keys, which are built several times).
#[inline(always)]
pub fn sort_key(k: &mut [usize; 4], n: usize) {
    #[inline(always)]
    fn cs(k: &mut [usize; 4], i: usize, j: usize) {
        let (a, b) = (k[i], k[j]);
        k[i] = a.min(b);
        k[j] = a.max(b);
    }
    match n {
        2 => cs(k, 0, 1),
        3 => {
            cs(k, 0, 1);
            cs(k, 1, 2);
            cs(k, 0, 1);
        }
        4 => {
            cs(k, 0, 1);
            cs(k, 2, 3);
            cs(k, 0, 2);
            cs(k, 1, 3);
            cs(k, 1, 2);
        }
        _ => k[..n].sort_unstable(),
    }
}

/// Orientation code of an entity given the global indices of its vertices in
/// the local (reference) order: the index of scikit-fem's state
/// (`skfem.element.element_transforms._global_state`) among `_states`. For 2
/// and 3 vertices the state is `argsort(g)`, numbered in
/// `itertools.permutations` order; for a quadrilateral (vertices in a cycle)
/// it starts at the smallest vertex `k0` and goes towards its smaller
/// neighbour (`d = +1` or `-1`), code `2 * k0 + (d == -1)`. 0 is the
/// reference orientation, and for edges 1 means reversed.
pub fn orientation_code(g: &[usize]) -> u8 {
    match g.len() {
        2 => (g[0] > g[1]) as u8,
        3 => {
            // argsort of the three indices
            let mut s = [0usize, 1, 2];
            s.sort_unstable_by_key(|&i| g[i]);
            const PERMS: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
            PERMS.iter().position(|p| *p == s).unwrap() as u8
        }
        4 => {
            let k0 = (0..4).min_by_key(|&i| g[i]).unwrap();
            let down = g[(k0 + 1) % 4] >= g[(k0 + 3) % 4];
            (2 * k0 + down as usize) as u8
        }
        _ => 0,
    }
}

/// Whether the orientation `code` of an entity with `n` vertices reverses it
/// (scikit-fem's `_is_odd`).
pub fn orientation_is_odd(n: usize, code: u8) -> bool {
    match n {
        2 => code == 1,
        3 => matches!(code, 1 | 2 | 5),
        4 => code % 2 == 1,
        _ => false,
    }
}

/// Result of numbering one kind of entity.
pub struct Numbering {
    /// entity id of each slot
    pub ids: Vec<usize>,
    /// first slot of each entity
    pub first: Vec<usize>,
    /// last slot of each entity (`NONE` if it occurs only once)
    pub last: Vec<usize>,
}

#[derive(Clone, Copy)]
pub(crate) struct Ptr(pub *mut usize);
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}
impl Ptr {
    #[inline]
    pub(crate) unsafe fn write(self, i: usize, v: usize) {
        *self.0.add(i) = v;
    }
}

/// Run `f(lo, hi)` over `0..n` in chunks of `CHUNK`, in parallel if allowed.
pub(crate) fn for_chunks<F: Fn(usize, usize) + Sync + Send>(n: usize, par: bool, f: F) {
    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    if par {
        (0..n.div_ceil(CHUNK)).into_par_iter().for_each(|c| f(c * CHUNK, ((c + 1) * CHUNK).min(n)));
        return;
    }
    let _ = par;
    if n > 0 {
        f(0, n);
    }
}

/// Map chunks of `0..n` to values, in order.
fn map_chunks<T: Send, F: Fn(usize, usize) -> T + Sync + Send>(n: usize, par: bool, f: F) -> Vec<T> {
    let nc = n.div_ceil(CHUNK);
    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    if par {
        return (0..nc).into_par_iter().map(|c| f(c * CHUNK, ((c + 1) * CHUNK).min(n))).collect();
    }
    let _ = par;
    (0..nc).map(|c| f(c * CHUNK, ((c + 1) * CHUNK).min(n))).collect()
}

#[derive(Clone, Copy)]
struct Ptr128(*mut u128);
unsafe impl Send for Ptr128 {}
unsafe impl Sync for Ptr128 {}

/// Place the packed slots into their buckets.
fn scatter<P: Fn(usize) -> (usize, u128) + Sync>(start: &[usize], nslots: usize, par: bool, pack: &P, out: Ptr128) {
    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    if par {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let next: Vec<AtomicUsize> = start[..start.len() - 1].iter().map(|&x| AtomicUsize::new(x)).collect();
        let next = &next;
        for_chunks(nslots, true, move |lo, hi| {
            let out = out;
            for s in lo..hi {
                let (v, x) = pack(s);
                let i = next[v].fetch_add(1, Ordering::Relaxed);
                unsafe { *out.0.add(i) = x };
            }
        });
        return;
    }
    let _ = par;
    let mut next = start.to_vec();
    for s in 0..nslots {
        let (v, x) = pack(s);
        unsafe { *out.0.add(next[v]) = x };
        next[v] += 1;
    }
}

/// Link the slots of a sorted `(key, slot)` run to the first slot of each key.
#[inline]
fn link<T, K: PartialEq>(v: &[T], key: impl Fn(&T) -> K, slot: impl Fn(&T) -> usize, rp: Ptr) {
    let mut i = 0;
    while i < v.len() {
        let mut j = i + 1;
        while j < v.len() && key(&v[j]) == key(&v[i]) {
            j += 1;
        }
        let f = slot(&v[i]);
        unsafe { rp.write(f, f) };
        for t in i + 1..j {
            let flag = if t + 1 == j { LAST } else { 0 };
            unsafe { rp.write(slot(&v[t]), f | flag) };
        }
        i = j;
    }
}

/// Number the entities given by `nslots` slots over `nv` vertices; `key(s)`
/// returns the sorted vertex tuple of slot `s` (`nk` vertices, padded with
/// `NONE`).
pub fn number<K: Fn(usize) -> [usize; 4] + Sync + Send>(nslots: usize, nv: usize, nk: usize, key: K) -> Numbering {
    assert!(nslots < LAST && (1..=4).contains(&nk));
    let par = nslots >= PAR_MIN_SLOTS && crate::parallel_threads() > 1;
    let bits = (usize::BITS - nv.leading_zeros()) as usize;
    // Within a bucket key[0] is known, so the rest of the key is packed with
    // the slot into one u128 (rest << 64 | slot) when it fits in 64 bits;
    // buckets are then sorted without touching the elements again.
    let packed = (nk - 1) * bits <= 64 && nv < u32::MAX as usize;
    let pack = |s: usize| -> (usize, u128) {
        let k = key(s);
        let mut r = 0u128;
        for &x in &k[1..nk] {
            r = (r << bits) | x as u128;
        }
        (k[0], (r << 64) | s as u128)
    };

    // 1. counting sort of the slots by their smallest vertex
    let mut start = vec![0usize; nv + 1];
    if packed {
        let mut m = vec![0u32; nslots];
        let p = m.as_mut_ptr() as usize;
        for_chunks(nslots, par, |lo, hi| {
            let m = unsafe { std::slice::from_raw_parts_mut((p as *mut u32).add(lo), hi - lo) };
            for (i, s) in (lo..hi).enumerate() {
                m[i] = key(s)[0] as u32;
            }
        });
        for &v in &m {
            start[v as usize + 1] += 1;
        }
    } else {
        for s in 0..nslots {
            start[key(s)[0] + 1] += 1;
        }
    }
    for v in 0..nv {
        start[v + 1] += start[v];
    }
    // scatter; the order inside a bucket is arbitrary in parallel and is
    // fixed by the sort below
    let mut b128: Vec<u128> = vec![];
    let mut bslot: Vec<usize> = vec![];
    if packed {
        b128 = vec![0; nslots];
        scatter(&start, nslots, par, &pack, Ptr128(b128.as_mut_ptr()));
    } else {
        bslot = vec![0; nslots];
        let mut next = start.clone();
        for s in 0..nslots {
            let v = key(s)[0];
            bslot[next[v]] = s;
            next[v] += 1;
        }
    }

    // 2. sort each bucket by (key, slot) and link every slot to the first
    //    slot of its key; the last slot of a group of two or more is flagged.
    let mut rep = vec![0usize; nslots];
    {
        let rp = Ptr(rep.as_mut_ptr());
        let start = &start;
        let key = &key;
        let (p128, pslot) = (b128.as_mut_ptr() as usize, bslot.as_mut_ptr() as usize);
        for_chunks(nv, par, move |v0, v1| {
            let mut keyed: Vec<([usize; 4], usize)> = vec![];
            for v in v0..v1 {
                let (lo, hi) = (start[v], start[v + 1]);
                if packed {
                    let b = unsafe { std::slice::from_raw_parts_mut((p128 as *mut u128).add(lo), hi - lo) };
                    b.sort_unstable();
                    link(b, |x| *x >> 64, |x| (*x as u64) as usize, rp);
                } else {
                    let b = unsafe { std::slice::from_raw_parts((pslot as *const usize).add(lo), hi - lo) };
                    keyed.clear();
                    keyed.extend(b.iter().map(|&s| (key(s), s)));
                    // rare path (huge meshes); buckets are small, and an
                    // insertion sort adds no sort instantiation to the binary
                    for i in 1..keyed.len() {
                        let mut j = i;
                        while j > 0 && keyed[j - 1] > keyed[j] {
                            keyed.swap(j - 1, j);
                            j -= 1;
                        }
                    }
                    link(&keyed, |x| x.0, |x| x.1, rp);
                }
            }
        });
    }
    drop((b128, bslot, start));

    // 3. ids in order of first slots: count per chunk, scan, then fill
    let counts = map_chunks(nslots, par, |lo, hi| (lo..hi).filter(|&s| rep[s] == s).count());
    let mut base = Vec::with_capacity(counts.len());
    let mut n = 0;
    for c in &counts {
        base.push(n);
        n += c;
    }
    let mut ids = vec![0usize; nslots];
    let mut first = vec![0usize; n];
    let mut last = vec![NONE; n];
    {
        let ip = Ptr(ids.as_mut_ptr());
        let fp = Ptr(first.as_mut_ptr());
        let (rep, base) = (&rep, &base);
        for_chunks(nslots, par, move |lo, hi| {
            // serially there is one call covering everything
            let mut id = if par { base[lo / CHUNK] } else { 0 };
            for s in lo..hi {
                if rep[s] == s {
                    unsafe {
                        ip.write(s, id);
                        fp.write(id, s);
                    }
                    id += 1;
                }
            }
        });
        let lp = Ptr(last.as_mut_ptr());
        let idr = ids.as_ptr() as usize;
        for_chunks(nslots, par, move |lo, hi| {
            let ids = idr as *mut usize;
            for s in lo..hi {
                let r = rep[s];
                if r != s {
                    // reads only ids of first slots, all written above
                    let id = unsafe { *ids.add(r & !LAST) };
                    unsafe {
                        *ids.add(s) = id;
                        if r & LAST != 0 {
                            lp.write(id, s);
                        }
                    }
                }
            }
        });
    }
    Numbering { ids, first, last }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::mesh::FastMap;

    /// The classical first-occurrence numbering with a hash map.
    pub fn reference_numbering(nslots: usize, key: impl Fn(usize) -> [usize; 4]) -> Numbering {
        let mut map: FastMap<[usize; 4], usize> = FastMap::default();
        let (mut ids, mut first, mut last) = (vec![0; nslots], vec![], vec![]);
        for s in 0..nslots {
            let k = key(s);
            let id = *map.entry(k).or_insert_with(|| {
                first.push(s);
                last.push(NONE);
                first.len() - 1
            });
            if first[id] != s {
                last[id] = s;
            }
            ids[s] = id;
        }
        Numbering { ids, first, last }
    }

    #[test]
    fn matches_reference_on_random_keys() {
        // pseudo-random sorted pairs/triples with many repeats (incl. >2)
        let mut x: u64 = 12345;
        let mut rnd = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n) as usize
        };
        // nk = 4 with more than 2^21 vertices takes the unpacked path
        for (nslots, nv, nk) in [(10usize, 4usize, 3usize), (1000, 30, 3), (300_000, 2000, 3), (200_000, 100_000, 2), (100_000, 300, 4), (100_000, 3_000_000, 4)] {
            let keys: Vec<[usize; 4]> = (0..nslots)
                .map(|_| {
                    let mut k = [NONE; 4];
                    for x in &mut k[..nk] {
                        // a small pool of start vertices makes repeated keys likely
                        *x = rnd(nv as u64) % if nv > 1000 { 40 } else { nv };
                    }
                    k[nk - 1] = rnd(nv as u64);
                    k[..nk].sort_unstable();
                    k
                })
                .collect();
            let a = number(nslots, nv, nk, |s| keys[s]);
            let b = reference_numbering(nslots, |s| keys[s]);
            assert!(a.ids == b.ids && a.first == b.first && a.last == b.last, "nslots={nslots}");
        }
    }
}
