//! Approximate minimum degree (AMD) ordering.
//!
//! A port of the `amd` module of faer 0.24 (`faer::sparse::linalg::amd`,
//! MIT license, copyright sarah quiñones el kazdadi), which is itself a port of
//! SuiteSparse AMD (`amd_1`, `amd_2`, `amd_postorder`, `amd_post_tree`; BSD
//! 3-clause, copyright Timothy A. Davis, Patrick R. Amestoy and Iain S. Duff).
//! See `LICENSES/faer-MIT.txt` and `LICENSES/SuiteSparse-AMD-BSD-3-Clause.txt`.
//!
//! The algorithm and its tie-breaking are unchanged, so the permutations are
//! the same as faer's with `amd::Control::default()`: quotient graph with
//! element absorption, approximate external degrees, mass elimination of
//! indistinguishable nodes, aggressive absorption, dense rows (degree >
//! max(16, 10 sqrt(n))) ordered last, and a postorder of the assembly tree.
//! Workspace is plain `Vec`s and signed indices are `isize`.

const NONE: usize = usize::MAX;
/// `-1`, the signed "no index" of the original code
const EMPTY: isize = -1;
/// default `dense` parameter of SuiteSparse AMD
const DENSE: f64 = 10.0;
/// aggressive absorption (on by default in SuiteSparse AMD)
const AGGRESSIVE: bool = true;

#[inline(always)]
fn flip(i: isize) -> isize {
    -2 - i
}

#[inline(always)]
fn ux(i: isize) -> usize {
    i as usize
}

#[inline]
fn clear_flag(wflg: isize, wbig: isize, w: &mut [isize]) -> isize {
    if wflg < 2 || wflg >= wbig {
        for x in w {
            if *x != 0 {
                *x = 1;
            }
        }
        return 2;
    }
    wflg
}

/// Fill-reducing order of a symmetric pattern given as an adjacency structure
/// (`xadj`, `adj`: both triangles, sorted rows, without the diagonal).
/// Returns `perm` with `perm[new] = old`. Total: any `n` (including 0), empty
/// rows and disconnected graphs.
pub fn amd_order(n: usize, xadj: &[usize], adj: &[usize]) -> Vec<usize> {
    if n == 0 {
        return vec![];
    }
    assert!(xadj.len() == n + 1, "amd_order: xadj must have n + 1 entries");
    let mut len = vec![0isize; n];
    let nzaat = aat(n, xadj, adj, &mut len);
    let iwlen = nzaat + nzaat / 5 + n;
    let mut perm = vec![0isize; n];
    let mut perm_inv = vec![0isize; n];
    amd_1(n, xadj, adj, &mut perm, &mut perm_inv, &mut len, iwlen);
    perm.into_iter().map(ux).collect()
}

/// Rows of column `k` (sorted, possibly with duplicates).
#[inline(always)]
fn col<'a>(xadj: &[usize], adj: &'a [usize], k: usize) -> &'a [usize] {
    &adj[xadj[k]..xadj[k + 1]]
}

/// Degrees in the pattern of A + A^T without the diagonal (`len`), and their sum.
fn aat(n: usize, xadj: &[usize], adj: &[usize], len: &mut [isize]) -> usize {
    let mut t_p = vec![0usize; n];
    for k in 0..n {
        let mut seen = 0usize;
        let mut j_prev = NONE;
        for &j in col(xadj, adj, k) {
            if j_prev == j {
                continue;
            }
            j_prev = j;
            if j < k {
                seen += 1;
                len[j] += 1;
                len[k] += 1;
            } else {
                if j == k {
                    seen += 1;
                }
                break;
            }
            let mut seen_j = 0usize;
            let mut i_prev = NONE;
            for &i in &col(xadj, adj, j)[t_p[j]..] {
                if i_prev == i {
                    continue;
                }
                i_prev = i;
                if i < k {
                    len[i] += 1;
                    len[j] += 1;
                    seen_j += 1;
                } else {
                    if i == k {
                        seen_j += 1;
                    }
                    break;
                }
            }
            t_p[j] += seen_j;
        }
        t_p[k] = seen;
    }
    for j in 0..n {
        let mut i_prev = NONE;
        for &i in &col(xadj, adj, j)[t_p[j]..] {
            if i_prev == i {
                continue;
            }
            i_prev = i;
            len[i] += 1;
            len[j] += 1;
        }
    }
    len.iter().map(|&l| ux(l)).sum()
}

/// Build the quotient graph's initial adjacency lists (`iw`) and run `amd_2`.
fn amd_1(
    n: usize,
    xadj: &[usize],
    adj: &[usize],
    perm: &mut [isize],
    perm_inv: &mut [isize],
    len: &mut [isize],
    iwlen: usize,
) {
    let mut p_e = vec![0isize; n];
    let mut s_p = vec![0isize; n];
    let mut i_w = vec![0isize; iwlen];
    let mut pfree = 0isize;
    for j in 0..n {
        p_e[j] = pfree;
        s_p[j] = pfree;
        pfree += len[j];
    }
    let pfree = ux(pfree);
    assert!(iwlen >= pfree + n);
    {
        let mut t_p = vec![0usize; n];
        for k in 0..n {
            let mut seen = 0usize;
            let mut j_prev = NONE;
            for &j in col(xadj, adj, k) {
                if j_prev == j {
                    continue;
                }
                j_prev = j;
                if j < k {
                    i_w[ux(s_p[j])] = k as isize;
                    s_p[j] += 1;
                    i_w[ux(s_p[k])] = j as isize;
                    s_p[k] += 1;
                    seen += 1;
                } else {
                    if j == k {
                        seen += 1;
                    }
                    break;
                }
                let mut seen_j = 0usize;
                let mut i_prev = NONE;
                for &i in &col(xadj, adj, j)[t_p[j]..] {
                    if i_prev == i {
                        continue;
                    }
                    i_prev = i;
                    if i < k {
                        i_w[ux(s_p[i])] = j as isize;
                        s_p[i] += 1;
                        i_w[ux(s_p[j])] = i as isize;
                        s_p[j] += 1;
                        seen_j += 1;
                    } else {
                        if i == k {
                            seen_j += 1;
                        }
                        break;
                    }
                }
                t_p[j] += seen_j;
            }
            t_p[k] = seen;
        }
        for j in 0..n {
            let mut i_prev = NONE;
            for &i in &col(xadj, adj, j)[t_p[j]..] {
                if i_prev == i {
                    continue;
                }
                i_prev = i;
                i_w[ux(s_p[i])] = j as isize;
                s_p[i] += 1;
                i_w[ux(s_p[j])] = i as isize;
                s_p[j] += 1;
            }
        }
    }
    debug_assert!(s_p[n - 1] == pfree as isize);
    amd_2(&mut p_e, &mut i_w, len, pfree, perm_inv, perm);
}

/// The minimum degree loop. On return `last[k]` is the k-th pivot (`perm`)
/// and `next[i]` the position of `i` (`perm_inv`).
#[allow(clippy::comparison_chain)]
fn amd_2(pe: &mut [isize], iw: &mut [isize], len: &mut [isize], pfree: usize, next: &mut [isize], last: &mut [isize]) {
    let n = pe.len();
    let mut pfree = pfree;
    let iwlen = iw.len();
    let mut mindeg = 0usize;
    let mut lemax = 0usize;
    let mut nel = 0usize;
    let mut me: isize = EMPTY;
    let dense = ((DENSE * (n as f64).sqrt()) as usize).max(16).min(n);
    let mut w = vec![1isize; n];
    let mut nv = vec![1isize; n];
    let mut elen = vec![0isize; n];
    let wbig = isize::MAX - n as isize;
    let mut wflg: isize = 0;
    let mut ndense: isize = 0;
    {
        let mut head = vec![EMPTY; n];
        let mut degree = vec![EMPTY; n];
        last.fill(EMPTY);
        next.fill(EMPTY);
        degree.copy_from_slice(len);
        for i in 0..n {
            let deg = ux(degree[i]);
            if deg == 0 {
                elen[i] = flip(1);
                nel += 1;
                pe[i] = EMPTY;
                w[i] = 0;
            } else if deg > dense {
                ndense += 1;
                nv[i] = 0;
                elen[i] = EMPTY;
                pe[i] = EMPTY;
                nel += 1;
            } else {
                let inext = head[deg];
                if inext != EMPTY {
                    last[ux(inext)] = i as isize;
                }
                next[i] = inext;
                head[deg] = i as isize;
            }
        }
        while nel < n {
            // pivot of minimum approximate degree
            let mut deg = mindeg;
            while deg < n {
                me = head[deg];
                if me != EMPTY {
                    break;
                }
                deg += 1;
            }
            mindeg = deg;
            let me = ux(me);
            let inext = next[me];
            if inext != EMPTY {
                last[ux(inext)] = EMPTY;
            }
            head[deg] = inext;
            let elenme = elen[me];
            let mut nvpiv = nv[me];
            nel += ux(nvpiv);
            nv[me] = -nvpiv;
            let mut degme = 0usize;
            let mut pme1: isize;
            let mut pme2: isize;
            // construct the new element Lme
            if elenme == 0 {
                pme1 = pe[me];
                pme2 = pme1 - 1;
                for p in ux(pme1)..ux(pme1 + len[me]) {
                    let i = ux(iw[p]);
                    let nvi = nv[i];
                    if nvi > 0 {
                        degme += ux(nvi);
                        nv[i] = -nvi;
                        pme2 += 1;
                        iw[ux(pme2)] = i as isize;
                        let ilast = last[i];
                        let inext = next[i];
                        if inext != EMPTY {
                            last[ux(inext)] = ilast;
                        }
                        if ilast != EMPTY {
                            next[ux(ilast)] = inext;
                        } else {
                            head[ux(degree[i])] = inext;
                        }
                    }
                }
            } else {
                let mut p = ux(pe[me]);
                pme1 = pfree as isize;
                let slenme = ux(len[me] - elenme);
                for knt1 in 1..ux(elenme) + 2 {
                    let e;
                    let mut pj: isize;
                    let ln;
                    if knt1 as isize > elenme {
                        e = me;
                        pj = p as isize;
                        ln = slenme;
                    } else {
                        e = ux(iw[p]);
                        p += 1;
                        pj = pe[e];
                        ln = ux(len[e]);
                    }
                    for knt2 in 1..ln + 1 {
                        let i = ux(iw[ux(pj)]);
                        pj += 1;
                        let nvi = nv[i];
                        if nvi > 0 {
                            if pfree >= iwlen {
                                // compress iw
                                pe[me] = p as isize;
                                len[me] -= knt1 as isize;
                                if len[me] == 0 {
                                    pe[me] = EMPTY;
                                }
                                pe[e] = pj;
                                len[e] = (ln - knt2) as isize;
                                if len[e] == 0 {
                                    pe[e] = EMPTY;
                                }
                                for (j, pe) in pe.iter_mut().enumerate() {
                                    let pn = *pe;
                                    if pn >= 0 {
                                        let pn = ux(pn);
                                        *pe = iw[pn];
                                        iw[pn] = flip(j as isize);
                                    }
                                }
                                let mut psrc = 0usize;
                                let mut pdst = 0usize;
                                let pend = ux(pme1);
                                while psrc < pend {
                                    let j = flip(iw[psrc]);
                                    psrc += 1;
                                    if j >= 0 {
                                        let j = ux(j);
                                        iw[pdst] = pe[j];
                                        pe[j] = pdst as isize;
                                        pdst += 1;
                                        let lenj = ux(len[j]);
                                        if lenj > 0 {
                                            iw.copy_within(psrc..psrc + lenj - 1, pdst);
                                            psrc += lenj - 1;
                                            pdst += lenj - 1;
                                        }
                                    }
                                }
                                let p1 = pdst;
                                iw.copy_within(ux(pme1)..pfree, pdst);
                                pdst += pfree - ux(pme1);
                                pme1 = p1 as isize;
                                pfree = pdst;
                                pj = pe[e];
                                p = ux(pe[me]);
                            }
                            degme += ux(nvi);
                            nv[i] = -nvi;
                            iw[pfree] = i as isize;
                            pfree += 1;
                            let ilast = last[i];
                            let inext = next[i];
                            if inext != EMPTY {
                                last[ux(inext)] = ilast;
                            }
                            if ilast != EMPTY {
                                next[ux(ilast)] = inext;
                            } else {
                                head[ux(degree[i])] = inext;
                            }
                        }
                    }
                    if e != me {
                        // element absorption
                        pe[e] = flip(me as isize);
                        w[e] = 0;
                    }
                }
                pme2 = pfree as isize - 1;
            }
            degree[me] = degme as isize;
            pe[me] = pme1;
            len[me] = pme2 - pme1 + 1;
            elen[me] = flip(nvpiv + degme as isize);
            wflg = clear_flag(wflg, wbig, &mut w);
            assert!(pme1 >= 0);
            // |Le \ Lme| for all elements e
            for pme in ux(pme1)..ux(pme2 + 1) {
                let i = ux(iw[pme]);
                let eln = elen[i];
                if eln > 0 {
                    let nvi = -nv[i];
                    let wnvi = wflg - nvi;
                    let start = ux(pe[i]);
                    for &e in &iw[start..start + ux(eln)] {
                        let e = ux(e);
                        let mut we = w[e];
                        if we >= wflg {
                            we -= nvi;
                        } else if we != 0 {
                            we = degree[e] + wnvi;
                        }
                        w[e] = we;
                    }
                }
            }
            // degree update and element absorption
            for pme in ux(pme1)..ux(pme2 + 1) {
                let i = ux(iw[pme]);
                let p1 = ux(pe[i]);
                let p2 = p1 + ux(elen[i]);
                let mut pn = p1;
                let mut hash = 0usize;
                deg = 0usize;
                if AGGRESSIVE {
                    for p in p1..p2 {
                        let e = ux(iw[p]);
                        let we = w[e];
                        if we != 0 {
                            let dext = we - wflg;
                            if dext > 0 {
                                deg += ux(dext);
                                iw[pn] = e as isize;
                                pn += 1;
                                hash = hash.wrapping_add(e);
                            } else {
                                pe[e] = flip(me as isize);
                                w[e] = 0;
                            }
                        }
                    }
                } else {
                    for p in p1..p2 {
                        let e = ux(iw[p]);
                        let we = w[e];
                        if we != 0 {
                            let dext = ux(we - wflg);
                            deg += dext;
                            iw[pn] = e as isize;
                            pn += 1;
                            hash = hash.wrapping_add(e);
                        }
                    }
                }
                elen[i] = (pn - p1 + 1) as isize;
                let p3 = pn;
                let p4 = p1 + ux(len[i]);
                for p in p2..p4 {
                    let j = ux(iw[p]);
                    let nvj = nv[j];
                    if nvj > 0 {
                        deg += ux(nvj);
                        iw[pn] = j as isize;
                        pn += 1;
                        hash = hash.wrapping_add(j);
                    }
                }
                if elen[i] == 1 && p3 == pn {
                    // mass elimination
                    pe[i] = flip(me as isize);
                    let nvi = -nv[i];
                    assert!(nvi >= 0);
                    degme -= ux(nvi);
                    nvpiv += nvi;
                    nel += ux(nvi);
                    nv[i] = 0;
                    elen[i] = EMPTY;
                } else {
                    degree[i] = degree[i].min(deg as isize);
                    iw[pn] = iw[p3];
                    iw[p3] = iw[p1];
                    iw[p1] = me as isize;
                    len[i] = (pn - p1 + 1) as isize;
                    hash %= n;
                    let j = head[hash];
                    if j <= EMPTY {
                        next[i] = flip(j);
                        head[hash] = flip(i as isize);
                    } else {
                        next[i] = last[ux(j)];
                        last[ux(j)] = i as isize;
                    }
                    last[i] = hash as isize;
                }
            }
            degree[me] = degme as isize;
            lemax = lemax.max(degme);
            wflg += lemax as isize;
            wflg = clear_flag(wflg, wbig, &mut w);
            // supervariable detection
            for pme in ux(pme1)..ux(pme2 + 1) {
                let mut i = ux(iw[pme]);
                if nv[i] < 0 {
                    let hash = ux(last[i]);
                    let j = head[hash];
                    if j == EMPTY {
                        i = NONE;
                    } else if j < EMPTY {
                        i = ux(flip(j));
                        head[hash] = EMPTY;
                    } else {
                        i = ux(last[ux(j)]);
                        last[ux(j)] = EMPTY;
                    }
                    while i != NONE && next[i] != EMPTY {
                        let ln = len[i];
                        let eln = elen[i];
                        for p in ux(pe[i] + 1)..ux(pe[i] + ln) {
                            w[ux(iw[p])] = wflg;
                        }
                        let mut jlast = i;
                        let mut j = ux(next[i]);
                        while j != NONE {
                            let mut ok = len[j] == ln && elen[j] == eln;
                            if ok {
                                for p in ux(pe[j] + 1)..ux(pe[j] + ln) {
                                    if w[ux(iw[p])] != wflg {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok {
                                pe[j] = flip(i as isize);
                                nv[i] += nv[j];
                                nv[j] = 0;
                                elen[j] = EMPTY;
                                j = ux(next[j]);
                                next[jlast] = j as isize;
                            } else {
                                jlast = j;
                                j = ux(next[j]);
                            }
                        }
                        wflg += 1;
                        i = ux(next[i]);
                    }
                }
            }
            // finalize the new element and restore the degree lists
            let mut p = ux(pme1);
            let nleft = n - nel;
            for pme in ux(pme1)..ux(pme2 + 1) {
                let i = ux(iw[pme]);
                let nvi = -nv[i];
                if nvi > 0 {
                    nv[i] = nvi;
                    deg = ux(degree[i]) + degme - ux(nvi);
                    deg = deg.min(nleft - ux(nvi));
                    let inext = head[deg];
                    if inext != EMPTY {
                        last[ux(inext)] = i as isize;
                    }
                    next[i] = inext;
                    last[i] = EMPTY;
                    head[deg] = i as isize;
                    mindeg = mindeg.min(deg);
                    degree[i] = deg as isize;
                    iw[p] = i as isize;
                    p += 1;
                }
            }
            nv[me] = nvpiv;
            len[me] = p as isize - pme1;
            if len[me] == 0 {
                pe[me] = EMPTY;
                w[me] = 0;
            }
            if elenme != 0 {
                pfree = p;
            }
        }
        // assembly tree: parents of elements and variables
        for pe in pe.iter_mut() {
            *pe = flip(*pe);
        }
        for elen in elen.iter_mut() {
            *elen = flip(*elen);
        }
        for i in 0..n {
            if nv[i] == 0 {
                let mut j = ux(pe[i]);
                if j == NONE {
                    continue;
                }
                while nv[j] == 0 {
                    j = ux(pe[j]);
                }
                let e = j as isize;
                let mut j = i;
                while nv[j] == 0 {
                    let jnext = pe[j];
                    pe[j] = e;
                    j = ux(jnext);
                }
            }
        }
    }
    postorder(&mut w, pe, &nv, &elen);
    let mut head = vec![EMPTY; n];
    next.fill(EMPTY);
    for (e, &k) in w.iter().enumerate() {
        if k != EMPTY {
            head[ux(k)] = e as isize;
        }
    }
    nel = 0;
    for &e in head.iter() {
        if e == EMPTY {
            break;
        }
        let e = ux(e);
        next[e] = nel as isize;
        nel += ux(nv[e]);
    }
    assert!(nel == n - ux(ndense));
    for i in 0..n {
        if nv[i] == 0 {
            let e = pe[i];
            if e != EMPTY {
                let e = ux(e);
                next[i] = next[e];
                next[e] += 1;
            } else {
                next[i] = nel as isize;
                nel += 1;
            }
        }
    }
    assert!(nel == n);
    for i in 0..n {
        last[ux(next[i])] = i as isize;
    }
}

/// Postorder of the assembly tree (`etree`, `EMPTY` for roots) of the
/// principal elements (`nv > 0`), the largest child of every node last.
fn postorder(order: &mut [isize], etree: &[isize], nv: &[isize], f_size: &[isize]) {
    let n = order.len();
    if n == 0 {
        return;
    }
    let mut child = vec![EMPTY; n];
    let mut sibling = vec![EMPTY; n];
    let mut stack = vec![0isize; n];
    for j in (0..n).rev() {
        if nv[j] > 0 {
            let parent = etree[j];
            if parent != EMPTY {
                let parent = ux(parent);
                sibling[j] = child[parent];
                child[parent] = j as isize;
            }
        }
    }
    for i in 0..n {
        if nv[i] > 0 && child[i] != EMPTY {
            let child_ = ux(child[i]);
            let mut fprev = EMPTY;
            let mut bigfprev = EMPTY;
            let mut bigf = EMPTY;
            let mut maxfrsize = EMPTY;
            let mut f = child_ as isize;
            while f != EMPTY {
                let f_ = ux(f);
                let frsize = f_size[f_];
                if frsize >= maxfrsize {
                    maxfrsize = frsize;
                    bigfprev = fprev;
                    bigf = f;
                }
                fprev = f;
                f = sibling[f_];
            }
            let bigf = ux(bigf);
            let fnext = sibling[bigf];
            if fnext != EMPTY {
                if bigfprev != EMPTY {
                    sibling[ux(bigfprev)] = fnext;
                } else {
                    child[i] = fnext;
                }
                let fprev = ux(fprev);
                sibling[bigf] = EMPTY;
                sibling[fprev] = bigf as isize;
            }
        }
    }
    order.fill(EMPTY);
    let mut k = 0usize;
    for i in 0..n {
        if etree[i] == EMPTY && nv[i] > 0 {
            k = post_tree(i, k, &mut child, &sibling, order, &mut stack);
        }
    }
}

/// Depth-first postorder of the subtree at `root`, numbering from `k`.
#[inline]
fn post_tree(root: usize, k: usize, child: &mut [isize], sibling: &[isize], order: &mut [isize], stack: &mut [isize]) -> usize {
    let mut top = 1usize;
    stack[0] = root as isize;
    let mut k = k;
    while top > 0 {
        let i = ux(stack[top - 1]);
        if child[i] != EMPTY {
            let child_ = ux(child[i]);
            let mut f = child_;
            loop {
                top += 1;
                if sibling[f] != EMPTY {
                    f = ux(sibling[f]);
                } else {
                    break;
                }
            }
            let mut t = top;
            let mut f = child_;
            loop {
                t -= 1;
                stack[t] = f as isize;
                if sibling[f] != EMPTY {
                    f = ux(sibling[f]);
                } else {
                    break;
                }
            }
            child[i] = EMPTY;
        } else {
            top -= 1;
            order[i] = k as isize;
            k += 1;
        }
    }
    k
}

#[cfg(test)]
mod tests {
    use super::amd_order;

    /// adjacency (both triangles, sorted, no diagonal) from an edge list
    pub fn adjacency(n: usize, edges: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
        let mut rows: Vec<Vec<usize>> = vec![vec![]; n];
        for &(a, b) in edges {
            if a != b {
                rows[a].push(b);
                rows[b].push(a);
            }
        }
        let mut xadj = vec![0];
        let mut adj = vec![];
        for r in &mut rows {
            r.sort_unstable();
            r.dedup();
            adj.extend_from_slice(r);
            xadj.push(adj.len());
        }
        (xadj, adj)
    }

    pub fn is_perm(p: &[usize], n: usize) -> bool {
        let mut seen = vec![false; n];
        p.len() == n && p.iter().all(|&i| i < n && !std::mem::replace(&mut seen[i], true))
    }

    pub fn grid(dims: &[usize]) -> (usize, Vec<(usize, usize)>) {
        let n: usize = dims.iter().product();
        let mut e = vec![];
        for v in 0..n {
            let mut stride = 1;
            let mut rest = v;
            for &d in dims {
                if rest % d + 1 < d {
                    e.push((v, v + stride));
                }
                rest /= d;
                stride *= d;
            }
        }
        (n, e)
    }

    /// deterministic pseudo-random graph
    pub fn random(n: usize, m: usize, seed: u64) -> Vec<(usize, usize)> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % n as u64) as usize
        };
        (0..m).map(|_| (next(), next())).collect()
    }

    /// named test graphs shared with the comparison against faer
    pub fn cases() -> Vec<(String, usize, Vec<(usize, usize)>)> {
        let mut v: Vec<(String, usize, Vec<(usize, usize)>)> = vec![];
        v.push(("n=0".into(), 0, vec![]));
        v.push(("n=1".into(), 1, vec![]));
        v.push(("n=2 edge".into(), 2, vec![(0, 1)]));
        v.push(("isolated 5".into(), 5, vec![]));
        v.push(("path 1000".into(), 1000, (0..999).map(|i| (i, i + 1)).collect()));
        v.push(("star 500".into(), 500, (1..500).map(|i| (0, i)).collect()));
        v.push(("cycle 64".into(), 64, (0..64).map(|i| (i, (i + 1) % 64)).collect()));
        let complete: Vec<_> = (0..40).flat_map(|i| (i + 1..40).map(move |j| (i, j))).collect();
        v.push(("complete 40".into(), 40, complete));
        let (n, e) = grid(&[70, 70]);
        v.push(("grid 70x70".into(), n, e));
        let (n, e) = grid(&[20, 20, 20]);
        v.push(("grid 20^3".into(), n, e));
        let (n, e) = grid(&[200, 150]);
        v.push(("grid 200x150".into(), n, e));
        // a few dense rows connected to everything
        let (n0, mut e) = grid(&[60, 60]);
        for d in 0..3 {
            e.extend((0..n0).map(|v| (n0 + d, v)));
        }
        v.push(("grid 60x60 + 3 dense".into(), n0 + 3, e));
        // dense rows only just above the threshold max(16, 10 sqrt(n))
        let (n0, mut e) = grid(&[30, 30]);
        for d in 0..2 {
            e.extend((0..320).map(|v| (n0 + d, (v * 7) % n0)));
        }
        v.push(("grid 30x30 + 2 rows of degree 320".into(), n0 + 2, e));
        // disconnected components with empty rows in between
        let (n1, e1) = grid(&[15, 15]);
        let mut e = e1.clone();
        e.extend(e1.iter().map(|&(a, b)| (a + n1 + 7, b + n1 + 7)));
        v.push(("two grids + 7 isolated".into(), 2 * n1 + 7, e));
        for (n, m, seed) in [(400, 1200, 1), (3000, 9000, 2), (20000, 80000, 3)] {
            v.push((format!("random n={n} m={m}"), n, random(n, m, seed)));
        }
        v
    }

    #[test]
    fn valid_permutations() {
        for (name, n, e) in cases() {
            let (xadj, adj) = adjacency(n, &e);
            let p = amd_order(n, &xadj, &adj);
            assert!(is_perm(&p, n), "{name}: not a permutation");
        }
    }

    #[test]
    fn dense_rows_last() {
        let (n0, mut e) = grid(&[60, 60]);
        for d in 0..3 {
            e.extend((0..n0).map(|v| (n0 + d, v)));
        }
        let n = n0 + 3;
        let (xadj, adj) = adjacency(n, &e);
        let p = amd_order(n, &xadj, &adj);
        let mut tail = p[n - 3..].to_vec();
        tail.sort_unstable();
        assert_eq!(tail, vec![n0, n0 + 1, n0 + 2]);
    }

    #[test]
    fn path_has_no_fill() {
        // a path is ordered without fill: every pivot has at most 2 neighbours
        // among the not yet eliminated vertices, and the factor has n - 1
        // off-diagonal entries
        let n = 300;
        let (xadj, adj) = adjacency(n, &(0..n - 1).map(|i| (i, i + 1)).collect::<Vec<_>>());
        let p = amd_order(n, &xadj, &adj);
        let mut pos = vec![0; n];
        for (k, &v) in p.iter().enumerate() {
            pos[v] = k;
        }
        // symbolic elimination with quotient-free sets
        let mut nbrs: Vec<std::collections::BTreeSet<usize>> =
            (0..n).map(|v| adj[xadj[v]..xadj[v + 1]].iter().copied().collect()).collect();
        let mut fill = 0;
        for &v in &p {
            let later: Vec<usize> = nbrs[v].iter().copied().filter(|&u| pos[u] > pos[v]).collect();
            fill += later.len();
            for &a in &later {
                for &b in &later {
                    if a != b {
                        nbrs[a].insert(b);
                    }
                }
            }
        }
        assert_eq!(fill, n - 1);
    }
}

#[cfg(test)]
pub(crate) use tests::{adjacency, cases, is_perm};
