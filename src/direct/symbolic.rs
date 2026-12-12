//! Symbolic analysis shared by the multifrontal Cholesky and LU factorisations:
//! fill-reducing ordering (nested dissection and AMD, whichever predicts fewer
//! flops), elimination tree, column counts, relaxed supernodes and the row
//! structure of every supernode (its frontal matrix index set).

pub const NONE: usize = usize::MAX;

/// Symmetric adjacency structure (no self loops) of A + A^T.
pub struct Graph {
    pub n: usize,
    pub xadj: Vec<usize>,
    pub adj: Vec<usize>,
}

impl Graph {
    pub fn from_csc(n: usize, colptr: &[usize], rowidx: &[usize]) -> Graph {
        // transpose pattern by counting sort (rows come out sorted)
        let nnz = colptr[n];
        let mut tptr = vec![0usize; n + 1];
        for &i in &rowidx[..nnz] {
            tptr[i + 1] += 1;
        }
        for i in 0..n {
            tptr[i + 1] += tptr[i];
        }
        let mut fill = tptr[..n].to_vec();
        let mut tidx = vec![0usize; nnz];
        for j in 0..n {
            for &i in &rowidx[colptr[j]..colptr[j + 1]] {
                tidx[fill[i]] = j;
                fill[i] += 1;
            }
        }
        // union of column j of A and of A^T (both sorted), without the diagonal
        let mut xadj = Vec::with_capacity(n + 1);
        xadj.push(0);
        let mut adj = Vec::with_capacity(2 * nnz);
        for j in 0..n {
            let (x, y) = (&rowidx[colptr[j]..colptr[j + 1]], &tidx[tptr[j]..tptr[j + 1]]);
            let (mut p, mut q) = (0, 0);
            let mut last = NONE;
            while p < x.len() || q < y.len() {
                let v = if q >= y.len() || (p < x.len() && x[p] <= y[q]) {
                    p += 1;
                    x[p - 1]
                } else {
                    q += 1;
                    y[q - 1]
                };
                if v != j && v != last {
                    adj.push(v);
                    last = v;
                }
            }
            xadj.push(adj.len());
        }
        Graph { n, xadj, adj }
    }
    #[inline]
    pub fn nbrs(&self, v: usize) -> &[usize] {
        &self.adj[self.xadj[v]..self.xadj[v + 1]]
    }
}

/// Elimination tree of the graph in the order `order` (position -> vertex);
/// parents are positions.
pub fn etree(g: &Graph, order: &[usize], pos: &[usize]) -> Vec<usize> {
    let n = g.n;
    let mut parent = vec![NONE; n];
    let mut anc = vec![NONE; n];
    for k in 0..n {
        for &u in g.nbrs(order[k]) {
            let mut i = pos[u];
            if i >= k {
                continue;
            }
            loop {
                let next = anc[i];
                if next == k {
                    break;
                }
                anc[i] = k;
                if next == NONE {
                    parent[i] = k;
                    break;
                }
                i = next;
            }
        }
    }
    parent
}

/// Column counts of L (diagonal included) by traversing row subtrees.
pub fn col_counts(g: &Graph, order: &[usize], pos: &[usize], parent: &[usize]) -> Vec<usize> {
    let n = g.n;
    let mut count = vec![1usize; n];
    let mut mark = vec![NONE; n];
    for k in 0..n {
        mark[k] = k;
        for &u in g.nbrs(order[k]) {
            let mut j = pos[u];
            if j >= k {
                continue;
            }
            while mark[j] != k {
                count[j] += 1;
                mark[j] = k;
                j = parent[j];
            }
        }
    }
    count
}

fn flops_of(counts: &[usize]) -> f64 {
    counts.iter().map(|&c| (c as f64) * (c as f64)).sum()
}

pub fn postorder(parent: &[usize]) -> Vec<usize> {
    let n = parent.len();
    let mut head = vec![NONE; n];
    let mut next = vec![NONE; n];
    for j in (0..n).rev() {
        if parent[j] != NONE {
            next[j] = head[parent[j]];
            head[parent[j]] = j;
        }
    }
    let mut post = Vec::with_capacity(n);
    let mut stack = vec![];
    for r in 0..n {
        if parent[r] != NONE {
            continue;
        }
        stack.push(r);
        while let Some(&top) = stack.last() {
            let c = head[top];
            if c == NONE {
                stack.pop();
                post.push(top);
            } else {
                head[top] = next[c];
                stack.push(c);
            }
        }
    }
    post
}

// ------------------------------------------------------------- orderings --

/// AMD ordering of the graph (skfemx's port of SuiteSparse AMD, `amd.rs`).
fn amd_order(g: &Graph) -> Vec<usize> {
    super::amd::amd_order(g.n, &g.xadj, &g.adj)
}

/// AMD ordering of the pattern of A + A^T.
pub fn amd_of_csc(n: usize, colptr: &[usize], rowidx: &[usize]) -> Vec<usize> {
    amd_order(&Graph::from_csc(n, colptr, rowidx))
}

/// Merge indistinguishable vertices (identical closed neighbourhoods), e.g.
/// the components of a vector field at one node. Returns the quotient graph
/// and the member lists of its vertices.
pub fn compress(g: &Graph) -> (Graph, Vec<Vec<usize>>) {
    let n = g.n;
    // cheap sample: if no sampled vertex has an indistinguishable neighbour,
    // assume there is nothing to merge (scalar problems)
    let closed_eq = |a: usize, b: usize| {
        let (x, y) = (g.nbrs(a), g.nbrs(b));
        x.len() == y.len()
            && x.iter().filter(|&&u| u != b).eq(y.iter().filter(|&&u| u != a))
    };
    let step = (n / 256).max(1);
    let any = (0..n).step_by(step).any(|v| g.nbrs(v).iter().any(|&u| closed_eq(v, u)));
    if !any {
        let g2 = Graph { n, xadj: g.xadj.clone(), adj: g.adj.clone() };
        return (g2, (0..n).map(|v| vec![v]).collect());
    }
    let mut key: Vec<(u64, usize)> = (0..n)
        .map(|v| {
            let mut h: u64 = (g.nbrs(v).len() as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut s: u64 = v as u64;
            for &u in g.nbrs(v) {
                s = s.wrapping_add(u as u64);
                h ^= (u as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93).rotate_left(17);
            }
            // closed neighbourhood: include v itself
            h ^= (v as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93).rotate_left(17);
            (h ^ s.wrapping_mul(31), v)
        })
        .collect();
    key.sort_unstable();
    let same = |a: usize, b: usize| {
        let (x, y) = (g.nbrs(a), g.nbrs(b));
        if x.len() != y.len() {
            return false;
        }
        // closed neighbourhoods: N(a) ∪ {a} == N(b) ∪ {b}
        let mut i = 0;
        let mut j = 0;
        let (mut xa, mut yb) = (false, false);
        loop {
            let xv = if i < x.len() { x[i] } else { NONE };
            let yv = if j < y.len() { y[j] } else { NONE };
            if xv == NONE && yv == NONE {
                return true;
            }
            // skip a in y and b in x (they are each other's neighbours)
            if yv == a && !yb {
                yb = true;
                j += 1;
                continue;
            }
            if xv == b && !xa {
                xa = true;
                i += 1;
                continue;
            }
            if xv != yv {
                return false;
            }
            i += 1;
            j += 1;
        }
    };
    let mut rep = vec![NONE; n];
    let mut members: Vec<Vec<usize>> = vec![];
    let mut cid = vec![NONE; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j < n && key[j].0 == key[i].0 {
            j += 1;
        }
        for a in i..j {
            let va = key[a].1;
            if rep[va] != NONE {
                continue;
            }
            rep[va] = va;
            cid[va] = members.len();
            let mut mem = vec![va];
            for bidx in a + 1..j {
                let vb = key[bidx].1;
                if rep[vb] == NONE && g.nbrs(va).binary_search(&vb).is_ok() && same(va, vb) {
                    rep[vb] = va;
                    cid[vb] = members.len();
                    mem.push(vb);
                }
            }
            members.push(mem);
        }
        i = j;
    }
    if members.len() == n {
        // nothing merged: keep the graph as it is
        let g2 = Graph { n, xadj: g.xadj.clone(), adj: g.adj.clone() };
        return (g2, (0..n).map(|v| vec![v]).collect());
    }
    // renumber groups by their smallest member, keeping the original locality
    for mem in members.iter_mut() {
        mem.sort_unstable();
    }
    let mut perm: Vec<usize> = (0..members.len()).collect();
    perm.sort_unstable_by_key(|&c| members[c][0]);
    let mut newid = vec![0usize; members.len()];
    for (k, &c) in perm.iter().enumerate() {
        newid[c] = k;
    }
    let members: Vec<Vec<usize>> = perm.iter().map(|&c| std::mem::take(&mut members[c])).collect();
    for c in cid.iter_mut() {
        *c = newid[*c];
    }
    let m = members.len();
    let mut xadj = vec![0usize];
    let mut adj = vec![];
    let mut mark = vec![NONE; m];
    for c in 0..m {
        mark[c] = c;
        let v = members[c][0];
        for &u in g.nbrs(v) {
            let cu = cid[u];
            if mark[cu] != c {
                mark[cu] = c;
                adj.push(cu);
            }
        }
        let s = xadj[c];
        adj[s..].sort_unstable();
        xadj.push(adj.len());
    }
    (Graph { n: m, xadj, adj }, members)
}

/// METIS multilevel nested dissection (METIS_NodeND) on the compressed graph,
/// with merged-vertex counts as vertex weights; `perm[new] = old`.
#[cfg(feature = "metis")]
pub fn metis_order(g0: &Graph) -> Option<Vec<usize>> {
    let (g, members) = compress(g0);
    metis_compressed(g0.n, &g, &members)
}

#[cfg(feature = "metis")]
fn metis_compressed(n0: usize, g: &Graph, members: &[Vec<usize>]) -> Option<Vec<usize>> {
    use metis_sys as m;
    let n = g.n;
    if n == 0 {
        return Some(vec![]);
    }
    if g.adj.is_empty() {
        return Some((0..n0).collect());
    }
    let mut nv = n as m::idx_t;
    let mut xadj: Vec<m::idx_t> = g.xadj.iter().map(|&v| v as m::idx_t).collect();
    let mut adj: Vec<m::idx_t> = g.adj.iter().map(|&v| v as m::idx_t).collect();
    let mut vwgt: Vec<m::idx_t> = members.iter().map(|mm| mm.len() as m::idx_t).collect();
    let weighted = vwgt.iter().any(|&w| w != 1);
    let mut opts = [0 as m::idx_t; m::METIS_NOPTIONS as usize];
    let mut perm = vec![0 as m::idx_t; n];
    let mut iperm = vec![0 as m::idx_t; n];
    let status = unsafe {
        m::METIS_SetDefaultOptions(opts.as_mut_ptr());
        opts[m::moptions_et_METIS_OPTION_SEED as usize] = 42;
        m::METIS_NodeND(
            &mut nv,
            xadj.as_mut_ptr(),
            adj.as_mut_ptr(),
            if weighted { vwgt.as_mut_ptr() } else { std::ptr::null_mut() },
            opts.as_mut_ptr(),
            perm.as_mut_ptr(),
            iperm.as_mut_ptr(),
        )
    };
    if status != m::rstatus_et_METIS_OK {
        return None;
    }
    let mut out = Vec::with_capacity(n0);
    for c in perm {
        out.extend_from_slice(&members[c as usize]);
    }
    Some(out)
}

#[cfg(not(feature = "metis"))]
pub fn metis_order(_g0: &Graph) -> Option<Vec<usize>> {
    None
}

#[cfg(not(feature = "metis"))]
fn metis_compressed(_n0: usize, _g: &Graph, _m: &[Vec<usize>]) -> Option<Vec<usize>> {
    None
}

/// METIS pays off when the factorization time it saves (about 40 % of the
/// flops of the BFS nested dissection) exceeds its own run time (about
/// 0.5 us per edge of the compressed graph). Factor rate on the build target:
/// ~10 GFlop/s in Wasm (single thread, simd128), ~30 GFlop/s natively.
/// Run METIS when flops_nd > METIS_K * edges.
#[cfg(target_family = "wasm")]
const METIS_K: f64 = 1.25e4;
#[cfg(not(target_family = "wasm"))]
const METIS_K: f64 = 3.75e4;

/// Nested dissection with BFS level-structure separators on the compressed
/// graph (vertex weights = merged dofs); small leaves kept in BFS order.
pub fn nested_dissection(g0: &Graph) -> Vec<usize> {
    let (g, members) = compress(g0);
    nd_compressed(g0.n, &g, &members)
}

fn nd_compressed(n0: usize, g: &Graph, members: &[Vec<usize>]) -> Vec<usize> {
    let prof = std::env::var("SKFEMX_PROFILE").is_ok();
    let t = std::time::Instant::now();
    let g0n = n0;
    let wt: Vec<usize> = members.iter().map(|m| m.len()).collect();
    let corder = nd_weighted(g, &wt);
    if prof {
        eprintln!("    nd_weighted: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    let mut out = Vec::with_capacity(g0n);
    for c in corder {
        out.extend_from_slice(&members[c]);
    }
    out
}

fn nd_weighted(g: &Graph, wt: &[usize]) -> Vec<usize> {
    let leaf: usize = std::env::var("SKFEMX_LEAF").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let n = g.n;
    let mut out = vec![NONE; n];
    let mut label = vec![NONE; n];
    let mut level = vec![NONE; n];
    let mut next_id = 0usize;
    let mut stack: Vec<(Vec<usize>, usize, usize)> = vec![((0..n).collect(), 0, NONE)];
    let mut queue: Vec<usize> = Vec::with_capacity(n);
    let mut insep = vec![false; n];
    while let Some((verts, lo, seed)) = stack.pop() {
        if verts.len() <= leaf {
            for (k, &v) in verts.iter().enumerate() {
                out[lo + k] = v;
            }
            continue;
        }
        let id = next_id;
        next_id += 1;
        for &v in &verts {
            label[v] = id;
        }
        let bfs = |start: usize, level: &mut [usize], queue: &mut Vec<usize>| -> usize {
            for &v in &verts {
                level[v] = NONE;
            }
            queue.clear();
            queue.push(start);
            level[start] = 0;
            let mut h = 0;
            while h < queue.len() {
                let v = queue[h];
                h += 1;
                let lv = level[v] + 1;
                for &u in g.nbrs(v) {
                    if label[u] == id && level[u] == NONE {
                        level[u] = lv;
                        queue.push(u);
                    }
                }
            }
            level[*queue.last().unwrap()] + 1
        };
        // seeded subsets need one sweep; otherwise two sweeps from an
        // arbitrary vertex to a far vertex of least degree
        let seeded_below: usize = std::env::var("SKFEMX_SEEDED").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
        let first = if seed != NONE && label[seed] == id && verts.len() < seeded_below { seed } else { verts[0] };
        let mut nlev = bfs(first, &mut level, &mut queue);
        if queue.len() < verts.len() {
            let comp: Vec<usize> = queue.clone();
            let rest: Vec<usize> = verts.iter().copied().filter(|&v| level[v] == NONE).collect();
            for &v in &verts {
                label[v] = NONE;
            }
            let nc = comp.len();
            stack.push((comp, lo, NONE));
            stack.push((rest, lo + nc, NONE));
            continue;
        }
        if first != seed {
            let last = level[*queue.last().unwrap()];
            let start = queue
                .iter()
                .rev()
                .take_while(|&&v| level[v] == last)
                .min_by_key(|&&v| g.nbrs(v).len())
                .copied()
                .unwrap();
            nlev = bfs(start, &mut level, &mut queue);
        }
        let mut size = vec![0usize; nlev];
        let mut total = 0usize;
        for &v in &verts {
            size[level[v]] += wt[v];
            total += wt[v];
        }
        let tf = total as f64;
        let mut best = (f64::INFINITY, NONE);
        let mut before = 0usize;
        for l in 0..nlev {
            let after = total - before - size[l];
            if l > 0 && l + 1 < nlev {
                let (a, b) = (before as f64, after as f64);
                if a >= 0.2 * tf && b >= 0.2 * tf {
                    let score = size[l] as f64 * (1.0 + (a - b).abs() / tf);
                    if score < best.0 {
                        best = (score, l);
                    }
                }
            }
            before += size[l];
        }
        if best.1 == NONE {
            let mut acc = 0;
            for l in 0..nlev {
                acc += size[l];
                if acc * 2 >= total {
                    best.1 = l.clamp(1, nlev.saturating_sub(2).max(1));
                    break;
                }
            }
        }
        let sl = best.1;
        let (mut pa, mut pb, mut sep) = (vec![], vec![], vec![]);
        for &v in &verts {
            let l = level[v];
            if l < sl {
                pa.push(v);
            } else if l > sl {
                pb.push(v);
            } else if g.nbrs(v).iter().any(|&u| label[u] == id && level[u] == sl + 1) {
                sep.push(v);
            } else {
                pa.push(v);
            }
        }
        // seeds for the children: neighbours of an end of the separator,
        // found by two sweeps over the (small) separator itself
        let (mut seed_a, mut seed_b) = (NONE, NONE);
        if !sep.is_empty() {
            for &v in &sep {
                insep[v] = true;
            }
            let sweep = |s0: usize, queue: &mut Vec<usize>, level: &mut [usize]| -> usize {
                for &v in &sep {
                    level[v] = NONE;
                }
                queue.clear();
                queue.push(s0);
                level[s0] = 0;
                let mut h = 0;
                while h < queue.len() {
                    let v = queue[h];
                    h += 1;
                    for &u in g.nbrs(v) {
                        if insep[u] && level[u] == NONE {
                            level[u] = level[v] + 1;
                            queue.push(u);
                        }
                    }
                }
                *queue.last().unwrap()
            };
            // the BFS levels are no longer needed; reuse `level` for the sweeps
            let e1 = sweep(sep[0], &mut queue, &mut level);
            let e = sweep(e1, &mut queue, &mut level);
            for &v in &sep {
                insep[v] = false;
            }
            // classify neighbours of e by side (label still set, level gone):
            // mark sides explicitly
            for &v in &pa {
                level[v] = 1;
            }
            for &v in &pb {
                level[v] = 2;
            }
            for &u in g.nbrs(e) {
                if label[u] == id {
                    if level[u] == 1 && seed_a == NONE {
                        seed_a = u;
                    } else if level[u] == 2 && seed_b == NONE {
                        seed_b = u;
                    }
                }
            }
        }
        for &v in &verts {
            label[v] = NONE;
        }
        let (na, nb) = (pa.len(), pb.len());
        for (k, &v) in sep.iter().enumerate() {
            out[lo + na + nb + k] = v;
        }
        if na == 0 || nb == 0 {
            // degenerate split: order the rest as a leaf
            let rest: Vec<usize> = pa.into_iter().chain(pb).collect();
            for (k, &v) in rest.iter().enumerate() {
                out[lo + k] = v;
            }
            continue;
        }
        stack.push((pa, lo, seed_a));
        stack.push((pb, lo + na, seed_b));
    }
    out
}


// -------------------------------------------------------------- analysis --

pub struct Symbolic {
    pub n: usize,
    /// position -> variable
    pub order: Vec<usize>,
    /// variable -> position
    pub pos: Vec<usize>,
    /// supernode s owns positions sn_start[s]..sn_start[s+1]
    pub sn_start: Vec<usize>,
    pub sn_parent: Vec<usize>,
    /// positions of the rows below each supernode (sorted)
    pub sn_rows: Vec<Vec<usize>>,
    pub nnz_l: usize,
    pub flops: f64,
    pub ordering: &'static str,
}

impl Symbolic {
    pub fn nsuper(&self) -> usize {
        self.sn_parent.len()
    }

    pub fn analyze(n: usize, colptr: &[usize], rowidx: &[usize]) -> Symbolic {
        Self::analyze_with(n, colptr, rowidx, None)
    }

    /// analyze with an externally supplied fill-reducing order (e.g. METIS)
    pub fn analyze_with(n: usize, colptr: &[usize], rowidx: &[usize], user: Option<Vec<usize>>) -> Symbolic {
        let prof = std::env::var("SKFEMX_PROFILE").is_ok();
        let t0 = std::time::Instant::now();
        let tick = |what: &str| if prof { eprintln!("  {what}: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3) };
        let g = Graph::from_csc(n, colptr, rowidx);
        tick("graph");
        let inv = |order: &[usize]| {
            let mut pos = vec![0; order.len()];
            for (k, &v) in order.iter().enumerate() {
                pos[v] = k;
            }
            pos
        };
        // ordering by predicted work: AMD alone for small problems; for
        // medium ones AMD first and nested dissection only if AMD's factor is
        // expensive (3D, saddle points); nested dissection for large meshes,
        // with AMD as a safeguard for graphs without good separators.
        // SKFEMX_ORDERING=amd|nd|race overrides.
        let mode = std::env::var("SKFEMX_ORDERING").unwrap_or_default();
        let nnz_a = g.adj.len() + n;
        let mut cands: Vec<(&'static str, Vec<usize>, Option<(Vec<usize>, Vec<usize>)>)> = vec![];
        let counts_of = |o: &[usize]| {
            let pos = inv(o);
            let parent = etree(&g, o, &pos);
            let cc = col_counts(&g, o, &pos, &parent);
            (parent, cc)
        };
        let run_amd = |cands: &mut Vec<_>| -> f64 {
            let p = amd_order(&g);
            let pc = counts_of(&p);
            let fl = flops_of(&pc.1);
            cands.push(("amd", p, Some(pc)));
            fl
        };
        let user_given = user.is_some();
        if let Some(u) = user {
            cands.push(("user", u, None));
        }
        let want_nd = if user_given { false } else { match mode.as_str() {
            "amd" => false,
            "nd" | "metis" => true,
            "race" => {
                run_amd(&mut cands);
                true
            }
            _ if n <= 3000 => false,
            _ if n <= 50000 => {
                let fl = run_amd(&mut cands);
                tick("amd");
                fl > 400.0 * nnz_a as f64
            }
            _ => true,
        } };
        if !want_nd && cands.is_empty() {
            run_amd(&mut cands);
            tick("amd");
        }
        if want_nd {
            let (gc, members) = compress(&g);
            tick("compress");
            let ecomp = gc.adj.len() as f64;
            let mut nd_flops = f64::INFINITY;
            // With threads, AMD and METIS run speculatively next to our own
            // nested dissection; the rules below then pick exactly the
            // candidates the sequential path would have computed.
            type Cand = (Vec<usize>, (Vec<usize>, Vec<usize>));
            let (mut spec_amd, mut spec_metis): (Option<Cand>, Option<Option<Cand>>) = (None, None);
            let mut nd_res: Option<Cand> = None;
            #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
            if crate::parallel_threads() > 1 && mode != "metis" && mode != "nd" {
                let want_amd = cands.is_empty();
                let ((a, b), c) = rayon::join(
                    || {
                        rayon::join(
                            || {
                                let nd = nd_compressed(n, &gc, &members);
                                let pc = counts_of(&nd);
                                (nd, pc)
                            },
                            || {
                                want_amd.then(|| {
                                    let p = amd_order(&g);
                                    let pc = counts_of(&p);
                                    (p, pc)
                                })
                            },
                        )
                    },
                    || {
                        metis_compressed(n, &gc, &members).map(|mo| {
                            let pc = counts_of(&mo);
                            (mo, pc)
                        })
                    },
                );
                nd_res = Some(a);
                spec_amd = b;
                spec_metis = Some(c);
                tick("nd + amd + metis (concurrent)");
            }
            if mode != "metis" {
                let (nd, (parent, cc)) = nd_res.take().unwrap_or_else(|| {
                    let nd = nd_compressed(n, &gc, &members);
                    tick("nd");
                    let pc = counts_of(&nd);
                    (nd, pc)
                });
                nd_flops = flops_of(&cc);
                if cands.is_empty() && mode != "nd" {
                    let nnz_l: usize = cc.iter().sum();
                    if nnz_l > 30 * nnz_a {
                        match spec_amd.take() {
                            Some((p, pc)) => cands.push(("amd", p, Some(pc))),
                            None => {
                                run_amd(&mut cands);
                                tick("amd (safeguard)");
                            }
                        }
                    }
                }
                cands.push(("nd", nd, Some((parent, cc))));
            }
            let try_metis = mode == "metis" || (mode != "nd" && nd_flops > METIS_K * ecomp);
            if try_metis {
                let mo = match spec_metis.take() {
                    Some(r) => r,
                    None => {
                        let r = metis_compressed(n, &gc, &members).map(|mo| {
                            let pc = counts_of(&mo);
                            (mo, pc)
                        });
                        tick("metis");
                        r
                    }
                };
                if let Some((mo, pc)) = mo {
                    cands.push(("metis", mo, Some(pc)));
                } else if mode == "metis" {
                    cands.push(("nd", nd_compressed(n, &gc, &members), None));
                }
            }
        }
        if cands.is_empty() {
            cands.push(("natural", (0..n).collect(), None));
        }
        // etree and column counts of each candidate; keep the cheapest
        let (name, order0, parent0, cc0) = cands
            .into_iter()
            .map(|(nm, o, pre)| {
                let (parent, cc) = pre.unwrap_or_else(|| {
                    let pos = inv(&o);
                    let parent = etree(&g, &o, &pos);
                    let cc = col_counts(&g, &o, &pos, &parent);
                    (parent, cc)
                });
                let sc = flops_of(&cc);
                if prof {
                    eprintln!("  {nm}: {:.3e} flops", sc);
                }
                (sc, nm, o, parent, cc)
            })
            .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
            .map(|(_, nm, o, p, c)| (nm, o, p, c))
            .unwrap();
        tick("etree+counts");
        // postorder: relabel order, parent and counts
        let post = postorder(&parent0);
        let mut newpos = vec![0usize; n];
        for (k, &j) in post.iter().enumerate() {
            newpos[j] = k;
        }
        let order1: Vec<usize> = post.iter().map(|&k| order0[k]).collect();
        let parent1: Vec<usize> = post
            .iter()
            .map(|&j| if parent0[j] == NONE { NONE } else { newpos[parent0[j]] })
            .collect();
        let cc: Vec<usize> = post.iter().map(|&j| cc0[j]).collect();
        tick("postorder");
        // fundamental supernodes
        let mut nchild = vec![0usize; n];
        for j in 0..n {
            if parent1[j] != NONE {
                nchild[parent1[j]] += 1;
            }
        }
        let mut fstart = vec![0usize];
        for j in 1..n {
            let merge = parent1[j - 1] == j && cc[j - 1] == cc[j] + 1 && nchild[j] == 1;
            if !merge {
                fstart.push(j);
            }
        }
        fstart.push(n);
        let nf = fstart.len() - 1;
        let mut fsuper = vec![0usize; n];
        for s in 0..nf {
            for j in fstart[s]..fstart[s + 1] {
                fsuper[j] = s;
            }
        }
        let fparent: Vec<usize> = (0..nf)
            .map(|s| {
                let p = parent1[fstart[s + 1] - 1];
                if p == NONE {
                    NONE
                } else {
                    fsuper[p]
                }
            })
            .collect();

        // relaxed amalgamation (CHOLMOD's default thresholds)
        let entries = |ns: f64, m: f64| ns * (ns + 1.0) / 2.0 + ns * m;
        let mut gns: Vec<f64> = (0..nf).map(|s| (fstart[s + 1] - fstart[s]) as f64).collect();
        let gm: Vec<f64> = (0..nf).map(|s| (cc[fstart[s]] - (fstart[s + 1] - fstart[s])) as f64).collect();
        let mut gz = vec![0.0f64; nf];
        let mut group = (0..nf).collect::<Vec<usize>>();
        let mut members: Vec<Vec<usize>> = (0..nf).map(|s| vec![s]).collect();
        let mut children: Vec<Vec<usize>> = vec![vec![]; nf];
        for s in 0..nf {
            if fparent[s] != NONE {
                children[fparent[s]].push(s);
            }
        }
        for p in 0..nf {
            for &c in &children[p].clone() {
                let ns = gns[p] + gns[c];
                let tot = entries(ns, gm[p]);
                let z = gz[p] + gz[c] + tot - entries(gns[p], gm[p]) - entries(gns[c], gm[c]);
                let r = z / tot;
                let ok = ns <= 4.0 || (ns <= 16.0 && r < 0.8) || (ns <= 48.0 && r < 0.1) || r < 0.05;
                if ok {
                    gns[p] = ns;
                    gz[p] = z;
                    let mv = std::mem::take(&mut members[c]);
                    for &x in &mv {
                        group[x] = p;
                    }
                    members[p].extend(mv);
                }
            }
        }
        // group tree and emission order (children groups first)
        let roots: Vec<usize> = (0..nf).filter(|&s| group[s] == s).collect();
        let mut gchildren: Vec<Vec<usize>> = vec![vec![]; nf];
        let mut groots = vec![];
        for &r in &roots {
            let p = fparent[r];
            if p == NONE {
                groots.push(r);
            } else {
                gchildren[group[p]].push(r);
            }
        }
        let mut order2 = Vec::with_capacity(n);
        let mut sn_start = vec![0usize];
        let mut emitted = vec![NONE; nf]; // group root -> supernode index
        let mut stack: Vec<(usize, usize)> = vec![];
        for &r in &groots {
            stack.push((r, 0));
            while let Some(&mut (gid, ref mut ci)) = stack.last_mut() {
                if *ci < gchildren[gid].len() {
                    let c = gchildren[gid][*ci];
                    *ci += 1;
                    stack.push((c, 0));
                } else {
                    stack.pop();
                    let mut mem = members[gid].clone();
                    mem.sort_unstable();
                    for s in mem {
                        for j in fstart[s]..fstart[s + 1] {
                            order2.push(order1[j]);
                        }
                    }
                    emitted[gid] = sn_start.len() - 1;
                    sn_start.push(order2.len());
                }
            }
        }
        tick("amalgamation");
        let pos2 = inv(&order2);
        let ns = sn_start.len() - 1;
        let mut sn_parent = vec![NONE; ns];
        for &r in &roots {
            let p = fparent[r];
            if p != NONE {
                sn_parent[emitted[r]] = emitted[group[p]];
            }
        }
        // row structures, bottom-up
        let mut sn_rows: Vec<Vec<usize>> = vec![vec![]; ns];
        let mut schildren: Vec<Vec<usize>> = vec![vec![]; ns];
        for s in 0..ns {
            if sn_parent[s] != NONE {
                schildren[sn_parent[s]].push(s);
            }
        }
        let mut mark = vec![NONE; n];
        let (mut nnz_l, mut flops) = (0usize, 0.0f64);
        for s in 0..ns {
            let (f, l) = (sn_start[s], sn_start[s + 1]);
            let mut rows = vec![];
            for j in f..l {
                for &u in g.nbrs(order2[j]) {
                    let i = pos2[u];
                    if i >= l && mark[i] != s {
                        mark[i] = s;
                        rows.push(i);
                    }
                }
            }
            for &c in &schildren[s] {
                for &i in &sn_rows[c] {
                    if i >= l && mark[i] != s {
                        mark[i] = s;
                        rows.push(i);
                    }
                }
            }
            rows.sort_unstable();
            let k = (l - f) as f64;
            let m = rows.len() as f64;
            nnz_l += ((k * (k + 1.0)) / 2.0 + k * m) as usize;
            // flops of the partial factorisation and the Schur update
            flops += k * k * k / 3.0 + k * k * m + k * m * m;
            sn_rows[s] = rows;
        }
        tick("structures");
        Symbolic { n, order: order2, pos: pos2, sn_start, sn_parent, sn_rows, nnz_l, flops, ordering: name }
    }
}
