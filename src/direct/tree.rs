//! Execution of a multifrontal factorization over the assembly tree.
//!
//! Serially, supernodes are processed in postorder with a LIFO stack of
//! update matrices, so the children of a front are assembled in decreasing
//! supernode order. With threads (cargo feature `parallel`, never in
//! WebAssembly), the tree is cut into
//!
//! * *subtree tasks*: maximal subtrees whose predicted work is below
//!   `SUBTREE_MIN`, each processed serially by the same loop over its
//!   contiguous postorder range, and
//! * *top fronts*: every other supernode, one task each, started by the last
//!   of its children to finish (atomic child counters; no recursion, so deep
//!   trees cannot overflow the stack).
//!
//! A top front assembles its children in decreasing supernode order, exactly
//! like the serial stack, and large top fronts split their dense updates
//! over column blocks (`kernels::gemm_sub_par`), which leaves every entry's
//! arithmetic unchanged. The factors are therefore bitwise identical for any
//! number of threads, and identical to the serial build.

use super::kernels::Work;
use super::symbolic::{Symbolic, NONE};

/// One kind of multifrontal factorization.
pub trait Fronts: Sync {
    /// Update passed from a front to its parent.
    type Up: Send;
    /// Per-supernode factor.
    type Out: Send;
    /// Factor supernode `s` given its children's updates in decreasing
    /// supernode order. `par`: the dense kernels may use threads.
    fn front(&self, s: usize, kids: Vec<Self::Up>, w: &mut Work, par: bool) -> Result<(Self::Out, Option<Self::Up>), String>;
}

/// Subtrees predicted to need fewer multiply-adds than this run as one
/// serial task: below ~0.1 ms of work, task overhead and lost cache reuse
/// cost more than the parallelism gains.
#[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
pub const SUBTREE_MIN: f64 = 2e6;
/// Factorizations predicted to need fewer multiply-adds than this run
/// serially altogether (a few milliseconds of work: 2D problems with a few
/// thousand unknowns must not get slower with threads).
#[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
pub const TREE_MIN: f64 = 5e7;
/// Top fronts with at least this many predicted multiply-adds use the
/// column-split dense kernels.
#[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
pub const FRONT_PAR_MIN: f64 = 1e7;

/// Extend-adds of more than this many entries into one front are split over
/// threads by destination columns (~1 ms of memory-bound work).
#[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
pub const EXTEND_ADD_PAR_MIN: usize = 1 << 19;

/// Run `job(lo, hi, data)` over column blocks lo..hi covering 0..ncols in
/// parallel, if `entries` (the amount of work) is large enough and threads
/// are available; returns false (and does nothing) otherwise. The blocks
/// must write disjoint memory.
#[allow(unused_variables)]
pub fn par_columns<D: Copy>(entries: usize, ncols: usize, job: impl Fn(usize, usize, Ptrs<D>) + Sync, data: D) -> bool {
    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    {
        let nt = rayon::current_num_threads();
        if nt > 1 && entries >= EXTEND_ADD_PAR_MIN && ncols >= 64 {
            use rayon::prelude::*;
            let cb = ((ncols + 4 * nt - 1) / (4 * nt)).max(16);
            let nb = (ncols + cb - 1) / cb;
            let d = Ptrs(data);
            (0..nb).into_par_iter().for_each(|b| job(b * cb, ((b + 1) * cb).min(ncols), d));
            return true;
        }
    }
    false
}

/// Raw pointers handed to parallel column-block jobs.
#[derive(Clone, Copy)]
pub struct Ptrs<D: Copy>(pub D);
// SAFETY: used only for jobs that write disjoint memory (see par_columns)
unsafe impl<D: Copy> Send for Ptrs<D> {}
unsafe impl<D: Copy> Sync for Ptrs<D> {}

/// Recycles the temporary buffers of one factorization (update matrices,
/// LU fronts) by power-of-two size class. Without it, malloc returns freed
/// blocks of several MB to the OS (munmap) while other threads page-fault
/// fresh memory in, and the two contend in the kernel: on a 4-core VM the
/// first factorization spent more time in the kernel than in arithmetic.
pub struct BufPool {
    free: std::sync::Mutex<(Vec<Vec<Vec<f64>>>, usize)>,
    /// serial factorization: plain lazily zeroed allocations (see `par_alloc`)
    lazy: bool,
}

/// Whether the factorizations allocate for parallel fronts.  With threads,
/// temporary buffers come from a pool and large ones request huge pages:
/// fresh memory faulted in by several threads at once was the bottleneck.
/// Serially, contribution blocks use `vec![0.0; n]`, which lets the OS zero
/// pages lazily, so parts that are never touched (their upper triangles)
/// never become resident; this keeps the serial peak memory close to what
/// it was.  Values are the same either way.
pub fn par_alloc() -> bool {
    crate::parallel_threads() > 1
}

/// Bytes kept in a pool at most; beyond it, freed buffers go back to malloc.
/// 128 MiB keeps the parallel first factorization free of page-fault
/// contention; 1 GiB added ~0.36 GiB to the peak RSS of a 206k-DOF 3D solve
/// for no measurable gain.
const POOL_MAX_BYTES: usize = 1 << 27;
/// Smaller buffers are left to malloc.
const POOL_MIN_LEN: usize = 1 << 14;

impl BufPool {
    pub fn new(par: bool) -> BufPool {
        BufPool { free: std::sync::Mutex::new((vec![Vec::new(); 64], 0)), lazy: !par }
    }
    /// A zeroed vector of length `len`.
    pub fn zeros(&self, len: usize) -> Vec<f64> {
        if self.lazy || len < POOL_MIN_LEN {
            return vec![0.0; len];
        }
        let class = len.next_power_of_two().trailing_zeros() as usize;
        let got = {
            let mut g = self.free.lock().unwrap();
            let v = g.0[class].pop();
            if let Some(v) = &v {
                g.1 -= v.capacity() * 8;
            }
            v
        };
        match got {
            Some(mut v) => {
                v.clear();
                v.resize(len, 0.0);
                v
            }
            None => {
                let mut v: Vec<f64> = Vec::with_capacity(1 << class);
                // SAFETY: f64 has no invalid bit patterns and the advice does
                // not read the memory; the zeros are written right after
                advise_huge(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr(), v.capacity()) });
                v.resize(len, 0.0);
                v
            }
        }
    }
    /// Give back a buffer obtained from `zeros`.
    pub fn give(&self, v: Vec<f64>) {
        let cap = v.capacity();
        if self.lazy || cap < POOL_MIN_LEN || !cap.is_power_of_two() {
            return;
        }
        let mut g = self.free.lock().unwrap();
        if g.1 + cap * 8 <= POOL_MAX_BYTES {
            g.1 += cap * 8;
            g.0[cap.trailing_zeros() as usize].push(v);
        }
    }
}

impl Default for BufPool {
    fn default() -> Self {
        Self::new(par_alloc())
    }
}

/// Predicted multiply-adds of the Cholesky front of supernode s.
pub fn front_work(sym: &Symbolic, s: usize) -> f64 {
    let k = (sym.sn_start[s + 1] - sym.sn_start[s]) as f64;
    let m = sym.sn_rows[s].len() as f64;
    k * k * k / 3.0 + k * k * m + k * m * m / 2.0
}

/// Serial postorder over supernodes lo..hi (a union of whole subtrees);
/// returns the outputs and the updates left on the stack (of the subtree
/// roots, in increasing order).
fn serial_range<F: Fronts>(
    sym: &Symbolic,
    f: &F,
    nchild: &[usize],
    lo: usize,
    hi: usize,
    w: &mut Work,
    mut out: impl FnMut(usize, F::Out),
) -> Result<Vec<Option<F::Up>>, String> {
    let mut stack: Vec<Option<F::Up>> = vec![];
    for s in lo..hi {
        let mut kids = Vec::with_capacity(nchild[s]);
        for _ in 0..nchild[s] {
            if let Some(u) = stack.pop().expect("assembly tree") {
                kids.push(u);
            }
        }
        let (o, up) = f.front(s, kids, w, false)?;
        out(s, o);
        if sym.sn_parent[s] != NONE {
            stack.push(up);
        }
    }
    Ok(stack)
}

/// Factor all supernodes; returns the per-supernode outputs.
pub fn run<F: Fronts>(sym: &Symbolic, f: &F) -> Result<Vec<F::Out>, String> {
    let ns = sym.nsuper();
    let mut nchild = vec![0usize; ns];
    for s in 0..ns {
        if sym.sn_parent[s] != NONE {
            nchild[sym.sn_parent[s]] += 1;
        }
    }
    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    {
        if rayon::current_num_threads() > 1 {
            let mut sub = vec![0.0f64; ns];
            let mut total = 0.0;
            for s in 0..ns {
                sub[s] += front_work(sym, s);
                if sym.sn_parent[s] != NONE {
                    let p = sym.sn_parent[s];
                    sub[p] += sub[s];
                } else {
                    total += sub[s];
                }
            }
            if std::env::var("SKFEMX_PROFILE").is_ok() {
                let ntop = (0..ns).filter(|&s| sub[s] >= SUBTREE_MIN).count();
                let wtop: f64 = (0..ns).filter(|&s| sub[s] >= SUBTREE_MIN).map(|s| front_work(sym, s)).sum();
                let wpar: f64 = (0..ns).map(|s| front_work(sym, s)).filter(|&w| w >= FRONT_PAR_MIN).sum();
                eprintln!("  tree: {ns} supernodes, total {total:.3e}, {ntop} top fronts with {:.0} % of the work, {:.0} % in fronts with split kernels",
                    100.0 * wtop / total, 100.0 * wpar / total);
            }
            if total >= TREE_MIN {
                return parallel::run(sym, f, &nchild, &sub);
            }
        }
    }
    let mut outs: Vec<Option<F::Out>> = (0..ns).map(|_| None).collect();
    let mut w = Work::default();
    serial_range(sym, f, &nchild, 0, ns, &mut w, |s, o| outs[s] = Some(o))?;
    Ok(outs.into_iter().map(|o| o.expect("every supernode factored")).collect())
}

#[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
mod parallel {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;

    struct Ctx<'a, F: Fronts> {
        sym: &'a Symbolic,
        f: &'a F,
        nchild: &'a [usize],
        /// children of each supernode, in decreasing order
        kids: Vec<Vec<usize>>,
        /// number of postorder descendants (the subtree of s is s+1-size..=s)
        size: Vec<usize>,
        work: Vec<f64>,
        /// unfinished children of each top front
        pending: Vec<AtomicUsize>,
        ups: Vec<Mutex<Option<F::Up>>>,
        outs: Vec<Mutex<Option<F::Out>>>,
        failed: AtomicBool,
        err: Mutex<Option<String>>,
    }

    impl<'a, F: Fronts> Ctx<'a, F> {
        fn fail(&self, e: String) {
            let mut g = self.err.lock().unwrap();
            if g.is_none() {
                *g = Some(e);
            }
            self.failed.store(true, Ordering::SeqCst);
        }

        /// the parent of s is ready once its last child is done
        fn done<'s>(&'s self, sc: &rayon::Scope<'s>, s: usize) {
            let p = self.sym.sn_parent[s];
            if p != NONE && self.pending[p].fetch_sub(1, Ordering::AcqRel) == 1 {
                sc.spawn(move |sc| self.top(sc, p));
            }
        }

        fn subtree<'s>(&'s self, sc: &rayon::Scope<'s>, r: usize) {
            if !self.failed.load(Ordering::Relaxed) {
                let mut w = Work::take();
                let lo = r + 1 - self.size[r];
                match serial_range(self.sym, self.f, self.nchild, lo, r + 1, &mut w, |s, o| {
                    *self.outs[s].lock().unwrap() = Some(o)
                }) {
                    Ok(mut st) => *self.ups[r].lock().unwrap() = st.pop().flatten(),
                    Err(e) => self.fail(e),
                }
                w.give();
            }
            self.done(sc, r);
        }

        fn top<'s>(&'s self, sc: &rayon::Scope<'s>, s: usize) {
            if !self.failed.load(Ordering::Relaxed) {
                let kids: Vec<F::Up> = self.kids[s].iter().filter_map(|&c| self.ups[c].lock().unwrap().take()).collect();
                let mut w = Work::take();
                match self.f.front(s, kids, &mut w, self.work[s] >= FRONT_PAR_MIN) {
                    Ok((o, up)) => {
                        *self.outs[s].lock().unwrap() = Some(o);
                        *self.ups[s].lock().unwrap() = up;
                    }
                    Err(e) => self.fail(e),
                }
                w.give();
            }
            self.done(sc, s);
        }
    }

    pub fn run<F: Fronts>(sym: &Symbolic, f: &F, nchild: &[usize], sub: &[f64]) -> Result<Vec<F::Out>, String> {
        let ns = sym.nsuper();
        let mut kids = vec![vec![]; ns];
        let mut size = vec![1usize; ns];
        for s in 0..ns {
            let p = sym.sn_parent[s];
            if p != NONE {
                kids[p].push(s);
                size[p] += size[s];
            }
        }
        for k in &mut kids {
            k.reverse();
        }
        let top: Vec<bool> = (0..ns).map(|s| sub[s] >= SUBTREE_MIN).collect();
        let ctx = Ctx {
            sym,
            f,
            nchild,
            pending: (0..ns).map(|s| AtomicUsize::new(kids[s].len())).collect(),
            kids,
            size,
            work: (0..ns).map(|s| front_work(sym, s)).collect(),
            ups: (0..ns).map(|_| Mutex::new(None)).collect(),
            outs: (0..ns).map(|_| Mutex::new(None)).collect(),
            failed: AtomicBool::new(false),
            err: Mutex::new(None),
        };
        let ctx = &ctx;
        rayon::scope(|sc| {
            for s in 0..ns {
                let p = sym.sn_parent[s];
                if !top[s] && (p == NONE || top[p]) {
                    sc.spawn(move |sc| ctx.subtree(sc, s));
                } else if top[s] && ctx.kids[s].is_empty() {
                    sc.spawn(move |sc| ctx.top(sc, s));
                }
            }
        });
        if let Some(e) = ctx.err.lock().unwrap().take() {
            return Err(e);
        }
        Ok(ctx.outs.iter().map(|o| o.lock().unwrap().take().expect("every supernode factored")).collect())
    }
}

/// Ask Linux for transparent huge pages on a large, still untouched buffer
/// (fewer page faults when it is first written; a no-op elsewhere).
#[allow(unused_variables)]
pub fn advise_huge<T: Copy>(v: &mut [T]) {
    #[cfg(all(target_os = "linux", not(target_os = "emscripten")))]
    {
        extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_HUGEPAGE: i32 = 14;
        const PAGE: usize = 4096;
        let bytes = std::mem::size_of_val(v);
        if bytes >= 4 << 20 {
            let a = v.as_mut_ptr() as usize;
            let lo = (a + PAGE - 1) / PAGE * PAGE;
            let hi = (a + bytes) / PAGE * PAGE;
            if hi > lo {
                // SAFETY: the range lies inside the allocation; advice only
                unsafe { madvise(lo as *mut std::ffi::c_void, hi - lo, MADV_HUGEPAGE) };
            }
        }
    }
}

/// Copy of `src` in a buffer with transparent huge pages requested.
pub fn copy_huge<T: Copy>(src: &[T]) -> Vec<T> {
    let mut v: Vec<T> = Vec::with_capacity(src.len());
    // SAFETY: advice only, on the untouched spare capacity
    advise_huge(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr(), v.capacity()) });
    v.extend_from_slice(src);
    v
}

/// `vec![0.0; len]`, with transparent huge pages requested for large sizes.
pub fn zeros_huge(len: usize) -> Vec<f64> {
    let mut v: Vec<f64> = Vec::with_capacity(len);
    // SAFETY: as in BufPool::zeros
    advise_huge(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr(), v.capacity()) });
    v.resize(len, 0.0);
    v
}
