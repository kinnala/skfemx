//! Partitioned, race-free assembly straight into CSR storage.
//!
//! The integration items of a basis are split into `B` compact blocks by
//! recursive coordinate bisection, where `B = clamp(nitems / per, 1, 256)`
//! and `per` is 4096 items for cheap elements, fewer for costly ones (see
//! `nblocks`): it depends on the basis only, never on the thread count.  A test DOF is
//! *owned* by a block when only that block's items touch it.  Items whose
//! test DOFs are all owned by their block are *interior*: their rows are
//! written by no other block, so all blocks assemble their interior items at
//! the same time.  The remaining *interface* items are assembled afterwards,
//! colour by colour, where blocks sharing a test DOF get different colours.
//! Rows are test DOFs, so the blocks write disjoint CSR rows (the scheme of
//! scikit-fem's cforms), and linear forms use the same partition.
//!
//! Every matrix or vector entry therefore receives its contributions in one
//! fixed order (interior items of its block, then interface items colour by
//! colour, each block in increasing item order), whatever the number of
//! threads, and the serial build uses exactly the same order: results are
//! bitwise identical everywhere.

use crate::assemble::Basis;
use crate::mesh::NONE;

#[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
use rayon::prelude::*;

/// Items per block for the cheapest elements (scalar P1 tets: 4x4 entries
/// at 4 points); costlier elements get proportionally fewer, down to
/// `MIN_ITEMS_PER_BLOCK`, so that a few thousand heavy elements (e.g. vector
/// Q1 hexes, 24x24 entries at 64 points) still split into enough blocks.
/// Depends on the basis only, never on the thread count.
const ITEMS_PER_BLOCK: usize = 4096;
const MIN_ITEMS_PER_BLOCK: usize = 256;
/// Work (entries x points) of the reference element above.
const REF_WORK: usize = 64;
const MAX_BLOCKS: usize = 256;
/// Bisection levels with more items than this run their halves in parallel.
const RCB_PAR_MIN: usize = 1 << 15;
/// Rows per task when building the pattern and the position map.
const ROW_CHUNK: usize = 4096;

/// Number of blocks for `nitems` items with `nb` basis functions and `nq`
/// quadrature points each.
pub fn nblocks(nitems: usize, nb: usize, nq: usize) -> usize {
    let work = (nb * nb * nq).max(1);
    let per = (ITEMS_PER_BLOCK * REF_WORK / work).clamp(MIN_ITEMS_PER_BLOCK, ITEMS_PER_BLOCK);
    (nitems / per).clamp(1, MAX_BLOCKS)
}

#[derive(Debug)]
pub struct Partition {
    /// interior items of each block, increasing
    pub interior: Vec<Vec<usize>>,
    /// interface items of each block, increasing
    pub iface: Vec<Vec<usize>>,
    /// blocks with interface items, grouped by colour
    pub colors: Vec<Vec<usize>>,
}

/// Raw pointer that may be shared by tasks writing disjoint entries.
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline(always)]
    pub fn get(self) -> *mut T {
        self.0
    }
}

/// Run `f(i)` for `i` in `0..n`, in parallel when allowed.
pub fn for_each<F: Fn(usize) + Sync + Send>(n: usize, par: bool, f: F) {
    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    if par && n > 1 {
        (0..n).into_par_iter().for_each(f);
        return;
    }
    let _ = par;
    (0..n).for_each(f);
}

pub fn map_range<T: Send, F: Fn(usize) -> T + Sync + Send>(n: usize, par: bool, f: F) -> Vec<T> {
    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    if par && n > 1 {
        return (0..n).into_par_iter().map(f).collect();
    }
    let _ = par;
    (0..n).map(f).collect()
}

fn join<A: FnOnce() + Send, B: FnOnce() + Send>(par: bool, a: A, b: B) {
    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    if par {
        rayon::join(a, b);
        return;
    }
    let _ = par;
    a();
    b();
}

/// `f64` bits mapped to `u64` so that integer order is `f64::total_cmp`.
#[inline]
fn ord_bits(x: f64) -> u64 {
    let b = x.to_bits();
    if b >> 63 == 1 { !b } else { b | 1 << 63 }
}

/// Recursive coordinate bisection into `nb` blocks of nearly equal size.
/// `keys` hold item indices in their low 64 bits; the high bits are set to
/// the coordinate along the split axis, so ties are broken by item index and
/// the result is unique.  (All sorting here is on `u128`, which keeps the
/// WebAssembly binary small.)
fn rcb(keys: &mut [u128], pts: &[[f64; 3]], dim: usize, nb: usize, out: &mut [Vec<usize>]) {
    let idx = |k: u128| (k as u64) as usize;
    if nb == 1 {
        let mut v: Vec<usize> = keys.iter().map(|&k| idx(k)).collect();
        v.sort_unstable();
        out[0] = v;
        return;
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for &k in keys.iter() {
        let p = &pts[idx(k)];
        for d in 0..dim {
            lo[d] = lo[d].min(p[d]);
            hi[d] = hi[d].max(p[d]);
        }
    }
    let mut ax = 0;
    for d in 1..dim {
        if hi[d] - lo[d] > hi[ax] - lo[ax] {
            ax = d;
        }
    }
    for k in keys.iter_mut() {
        let i = idx(*k);
        *k = ((ord_bits(pts[i][ax]) as u128) << 64) | i as u128;
    }
    let nb1 = nb / 2;
    let m = keys.len() * nb1 / nb;
    if m > 0 && m < keys.len() {
        // the m smallest keys go left; a full sort gives the same split and
        // reuses the sort already in the WebAssembly binary
        #[cfg(not(target_family = "wasm"))]
        keys.select_nth_unstable(m);
        #[cfg(target_family = "wasm")]
        keys.sort_unstable();
    }
    let (l, r) = keys.split_at_mut(m);
    let (ol, or) = out.split_at_mut(nb1);
    let par = l.len() + r.len() > RCB_PAR_MIN && crate::parallel_threads() > 1;
    join(par, || rcb(l, pts, dim, nb1, ol), || rcb(r, pts, dim, nb - nb1, or));
}

impl Partition {
    pub fn build(basis: &Basis) -> Partition {
        let mesh = &basis.mesh;
        // element midpoints (vertex averages) have gdim coordinates
        let dim = mesh.gdim;
        let nitems = basis.items.len();
        let nv = basis.dofs.nbfun;
        let nb = nblocks(nitems, nv, basis.nq());
        let edofs = &basis.dofs.element_dofs;
        let dofs_of = |it: usize| {
            let e = basis.items[it].0;
            &edofs[e * nv..(e + 1) * nv]
        };
        let mut blocks = vec![vec![]; nb];
        if nb == 1 {
            blocks[0] = (0..nitems).collect();
        } else {
            let nvc = mesh.nvc();
            let pts: Vec<[f64; 3]> = basis
                .items
                .iter()
                .map(|&(e, _)| {
                    let mut x = [0.0; 3];
                    for &v in mesh.cell_vertices(e) {
                        let p = mesh.vertex(v);
                        for d in 0..dim {
                            x[d] += p[d];
                        }
                    }
                    x.map(|c| c / nvc as f64)
                })
                .collect();
            let mut keys: Vec<u128> = (0..nitems as u128).collect();
            rcb(&mut keys, &pts, dim, nb, &mut blocks);
        }

        // owner block of every test DOF (SHARED if several blocks touch it)
        const SHARED: usize = NONE - 1;
        let mut owner = vec![NONE; basis.dofs.n];
        for (b, items) in blocks.iter().enumerate() {
            for &it in items {
                for &d in dofs_of(it) {
                    let o = &mut owner[d];
                    if *o == NONE {
                        *o = b;
                    } else if *o != b {
                        *o = SHARED;
                    }
                }
            }
        }
        let mut interior = vec![vec![]; nb];
        let mut iface = vec![vec![]; nb];
        for (b, items) in blocks.iter().enumerate() {
            for &it in items {
                if dofs_of(it).iter().all(|&d| owner[d] == b) {
                    interior[b].push(it);
                } else {
                    iface[b].push(it);
                }
            }
        }

        // conflict graph: blocks sharing a test DOF; greedy colouring in
        // block order
        // (dof << 64 | block), sorted
        let mut pairs: Vec<u128> = vec![];
        for (b, items) in iface.iter().enumerate() {
            for &it in items {
                for &d in dofs_of(it) {
                    if owner[d] == SHARED {
                        pairs.push(((d as u128) << 64) | b as u128);
                    }
                }
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        let pairs: Vec<(usize, usize)> = pairs.iter().map(|&x| ((x >> 64) as usize, (x as u64) as usize)).collect();
        let mut adj: Vec<Vec<usize>> = vec![vec![]; nb];
        let mut i = 0;
        while i < pairs.len() {
            let mut j = i;
            while j < pairs.len() && pairs[j].0 == pairs[i].0 {
                j += 1;
            }
            for a in i..j {
                for c in a + 1..j {
                    adj[pairs[a].1].push(pairs[c].1);
                    adj[pairs[c].1].push(pairs[a].1);
                }
            }
            i = j;
        }
        let mut color = vec![NONE; nb];
        let mut colors: Vec<Vec<usize>> = vec![];
        for b in 0..nb {
            if iface[b].is_empty() {
                continue;
            }
            let used: Vec<usize> = adj[b].iter().map(|&c| color[c]).filter(|&c| c != NONE).collect();
            let c = (0..).find(|c| !used.contains(c)).unwrap();
            color[b] = c;
            if c == colors.len() {
                colors.push(vec![]);
            }
            colors[c].push(b);
        }
        let p = Partition { interior, iface, colors };
        #[cfg(debug_assertions)]
        p.check(basis);
        p
    }

    /// Verify that concurrently assembled item sets touch disjoint test DOFs.
    pub fn check(&self, basis: &Basis) {
        let nv = basis.dofs.nbfun;
        let edofs = &basis.dofs.element_dofs;
        let mut seen = vec![NONE; basis.dofs.n];
        let stamp = |seen: &mut Vec<usize>, sets: &[&Vec<usize>], phase: &str| {
            for (b, items) in sets.iter().enumerate() {
                for &it in items.iter() {
                    let e = basis.items[it].0;
                    for &d in &edofs[e * nv..(e + 1) * nv] {
                        assert!(seen[d] == NONE || seen[d] == b, "{phase}: blocks {} and {b} share DOF {d}", seen[d]);
                        seen[d] = b;
                    }
                }
            }
        };
        stamp(&mut seen, &self.interior.iter().collect::<Vec<_>>(), "interior");
        for (c, bl) in self.colors.iter().enumerate() {
            seen.iter_mut().for_each(|s| *s = NONE);
            stamp(&mut seen, &bl.iter().map(|&b| &self.iface[b]).collect::<Vec<_>>(), &format!("colour {c}"));
        }
        let n: usize = self.interior.iter().chain(&self.iface).map(|v| v.len()).sum();
        assert_eq!(n, basis.items.len());
    }

    /// Run `job(items)` over the phases: all interior sets at once, then the
    /// interface sets colour by colour.
    pub fn run<F: Fn(&[usize]) + Sync + Send>(&self, par: bool, job: F) {
        for_each(self.interior.len(), par, |b| job(&self.interior[b]));
        for bl in &self.colors {
            for_each(bl.len(), par, |i| job(&self.iface[bl[i]]));
        }
    }
}

/// CSR pattern of a bilinear form on a basis pair (rows = test DOFs), with
/// the position of each element-matrix entry (`map[it * nv * nu + i * nu + j]`)
/// when cached.
#[derive(Debug)]
pub struct Plan {
    pub nrows: usize,
    pub ncols: usize,
    pub rowptr: Vec<usize>,
    pub colidx: Vec<usize>,
    pub map: Vec<u32>,
    /// first row of the run of identical rows each row belongs to (e.g. the
    /// components of a vector field at one node)
    pub rrep: Vec<usize>,
}

impl Plan {
    /// Union of the element blocks; with `with_map` the entry positions are
    /// stored as well (when the number of nonzeros fits 32 bits).
    pub fn build(ubasis: &Basis, vbasis: &Basis, with_map: bool) -> Plan {
        let (nu, nv) = (ubasis.dofs.nbfun, vbasis.dofs.nbfun);
        let (nrows, ncols) = (vbasis.dofs.n, ubasis.dofs.n);
        let nitems = vbasis.items.len();
        let par = nitems * nu * nv >= 1 << 16 && crate::parallel_threads() > 1;
        let ud = |it: usize| {
            let e = ubasis.items[it].0;
            &ubasis.dofs.element_dofs[e * nu..(e + 1) * nu]
        };
        let vd = |it: usize| {
            let e = vbasis.items[it].0;
            &vbasis.dofs.element_dofs[e * nv..(e + 1) * nv]
        };
        // items of every test DOF (counting sort)
        let mut start = vec![0usize; nrows + 1];
        for it in 0..nitems {
            for &i in vd(it) {
                start[i + 1] += 1;
            }
        }
        for i in 0..nrows {
            start[i + 1] += start[i];
        }
        let mut items = vec![0usize; start[nrows]];
        let mut next = start.clone();
        for it in 0..nitems {
            for &i in vd(it) {
                items[next[i]] = it;
                next[i] += 1;
            }
        }
        drop(next);
        // columns of each row, chunk by chunk
        let nchunks = nrows.div_ceil(ROW_CHUNK);
        let parts: Vec<(Vec<usize>, Vec<usize>, Vec<usize>)> = map_range(nchunks, par, |c| {
            let (i0, i1) = (c * ROW_CHUNK, ((c + 1) * ROW_CHUNK).min(nrows));
            let mut cnt = Vec::with_capacity(i1 - i0);
            let mut rep = Vec::with_capacity(i1 - i0);
            let mut cols = vec![];
            let mut row: Vec<usize> = vec![];
            for i in i0..i1 {
                // same items as the previous row: same columns
                if i > i0 && items[start[i]..start[i + 1]] == items[start[i - 1]..start[i]] {
                    let n = *cnt.last().unwrap();
                    cols.extend_from_within(cols.len() - n..);
                    cnt.push(n);
                    rep.push(*rep.last().unwrap());
                    continue;
                }
                rep.push(i);
                row.clear();
                for &it in &items[start[i]..start[i + 1]] {
                    row.extend_from_slice(ud(it));
                }
                row.sort_unstable();
                row.dedup();
                cnt.push(row.len());
                cols.extend_from_slice(&row);
            }
            (cnt, cols, rep)
        });
        drop((items, start));
        let mut rowptr = Vec::with_capacity(nrows + 1);
        rowptr.push(0);
        let mut offs = Vec::with_capacity(nchunks);
        let mut rrep = Vec::with_capacity(nrows);
        for (cnt, _, rep) in &parts {
            rrep.extend_from_slice(rep);
            offs.push(*rowptr.last().unwrap());
            for &c in cnt {
                rowptr.push(rowptr.last().unwrap() + c);
            }
        }
        let nnz = rowptr[nrows];
        let mut colidx = vec![0usize; nnz];
        {
            let cp = SyncPtr(colidx.as_mut_ptr());
            for_each(parts.len(), par, |c| {
                let src = &parts[c].1;
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), cp.get().add(offs[c]), src.len()) };
            });
        }
        let mut plan = Plan { nrows, ncols, rowptr, colidx, map: vec![], rrep };
        if with_map && nnz <= u32::MAX as usize {
            let len = nv * nu;
            let mut map = vec![0u32; nitems * len];
            let mp = SyncPtr(map.as_mut_ptr());
            let pl = &plan;
            let nch = nitems.div_ceil(ROW_CHUNK);
            for_each(nch, par, |c| {
                let mut pos = vec![0usize; len];
                for it in c * ROW_CHUNK..((c + 1) * ROW_CHUNK).min(nitems) {
                    pl.positions(vd(it), ud(it), &mut pos);
                    for (t, &p) in pos.iter().enumerate() {
                        unsafe { *mp.get().add(it * len + t) = p as u32 };
                    }
                }
            });
            plan.map = map;
        }
        plan
    }

    /// Positions of the entries (vd[i], ud[j]) in `colidx`, `out[i * nu + j]`.
    #[inline]
    pub fn positions(&self, vd: &[usize], ud: &[usize], out: &mut [usize]) {
        let nu = ud.len();
        'rows: for (i, &gi) in vd.iter().enumerate() {
            let s = self.rowptr[gi];
            // an identical row seen earlier in this element: same offsets
            for (ii, &gii) in vd[..i].iter().enumerate() {
                if self.rrep[gii] == self.rrep[gi] {
                    let si = self.rowptr[gii];
                    for j in 0..nu {
                        out[i * nu + j] = out[ii * nu + j] - si + s;
                    }
                    continue 'rows;
                }
            }
            let row = &self.colidx[s..self.rowptr[gi + 1]];
            for (j, &gj) in ud.iter().enumerate() {
                out[i * nu + j] = s + row.binary_search(&gj).expect("entry outside the assembly pattern");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::Element;
    use crate::mesh::Mesh;
    use crate::refcell::CellType;
    use std::sync::Arc;

    #[test]
    fn partition_phases_are_disjoint() {
        let mut p = vec![];
        let mut t = vec![];
        let n = 60;
        for j in 0..=n {
            for i in 0..=n {
                p.extend([i as f64 / n as f64, j as f64 / n as f64]);
            }
        }
        for j in 0..n {
            for i in 0..n {
                let v = j * (n + 1) + i;
                t.extend([v, v + 1, v + n + 1, v + 1, v + n + 2, v + n + 1]);
            }
        }
        let mesh = Arc::new(Mesh::new(CellType::Tri, 2, p, t).unwrap().refined());
        for name in ["TriP1", "TriP2"] {
            let elem = Arc::new(Element::parse(name).unwrap());
            let basis = Basis::new(Arc::clone(&mesh), elem, None, None).unwrap();
            let part = Partition::build(&basis);
            assert!(part.interior.len() > 1);
            part.check(&basis);
            assert!(part.interior.iter().map(|v| v.len()).sum::<usize>() > basis.items.len() / 2);
        }
    }
}
