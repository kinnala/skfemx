//! Splitting moving swept sheets along their fold (cusp) curves where `P_τ × P_x` degenerates,
//! so no candidate face holds a fold inside its domain.
//!
//! - Planar-face grazing sheets are developable envelopes of planes whose cusp curve (edge of
//!   regression) is linear in `x` (M. P. do Carmo, *Differential Geometry of Curves and Surfaces*,
//!   1976, §3-5; H. Pottmann and J. Wallner, *Computational Line Geometry*, 2001, ch. 6).
//! - General grazing-sheet cusp curves are followed by predictor-corrector continuation on
//!   `(P_τ × P_x)·n = 0` (V. I. Arnold, *Catastrophe Theory*, 3rd ed., ch. 6; J. W. Bruce and
//!   P. J. Giblin, *Curves and Singularities*, 2nd ed., ch. 7 and 11; E. L. Allgower and K. Georg,
//!   *Introduction to Numerical Continuation Methods*, 1990, ch. 2).
//! - Grid-free fold certification uses conservative Bézier patch tangent cones (T. W. Sederberg
//!   and R. J. Meyers, *Loop detection in surface patch intersections*, CAGD 5(2):161-171, 1988).

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use super::Ctx;
use super::charmap::CharMap;
use super::fins;
use super::graph::{self, Link, Region};
use super::region::{Along, Plane};
use super::roots::{Event, on_segment};
use super::tails::{self, Sheet, Step};
use crate::{
    Result,
    boolean::sew::PieceGeom,
    geom::{Bezier, Surface},
    math::{Point3, Vec2, Vec3},
    sweep::solid::grazing::fit_exact,
    tol,
};

/// Whether `surface` (fitted to `map` on `plane`) folds strictly inside `region`, certified without
/// a parameter grid via conservative Bézier tangent cones (Sederberg and Meyers 1988, §4).
pub(super) fn surface_folds_in(
    surface: &Surface,
    plane: &Plane,
    region: &Region,
    map: &dyn Fn(Vec2) -> Point3,
) -> bool {
    let Surface::Nurbs(ns) = surface else {
        return false;
    };
    let (mut lo, mut hi) = (
        Vec2::new(f64::INFINITY, f64::INFINITY),
        Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
    );
    for &(k, _) in region.loops.iter().flatten() {
        for p in &plane.links[k].pts {
            lo = Vec2::new(lo.x.min(p.x), lo.y.min(p.y));
            hi = Vec2::new(hi.x.max(p.x), hi.y.max(p.y));
        }
    }
    let scale = plane.scale();
    let h = Vec2::new(
        1e-6 * plane.scale().x.max(1e-300),
        1e-6 * (hi.y - lo.y).max(1e-300),
    );
    let normal = |q: Vec2| {
        let dx = map(q + Vec2::new(h.x, 0.0)) - map(q - Vec2::new(h.x, 0.0));
        let dy = map(q + Vec2::new(0.0, h.y)) - map(q - Vec2::new(0.0, h.y));
        dx.cross(dy)
    };
    // Distance in scaled plane units to `region`'s boundary links so a cusp lying ON the boundary
    // of a split sub-region is not flagged as a fold strictly inside it.
    let segs: Vec<(Vec2, Vec2)> = region
        .loops
        .iter()
        .flatten()
        .flat_map(|&(k, _)| plane.links[k].pts.windows(2).map(|w| (w[0], w[1])))
        .collect();
    let edge_dist = |q: Vec2| {
        let u = |p: Vec2| Vec2::new(p.x / scale.x, p.y / scale.y);
        let qu = u(q);
        segs.iter()
            .map(|&(a, b)| {
                let au = u(a);
                let d = u(b) - au;
                let t = ((qu - au).dot(d) / d.dot(d).max(1e-300)).clamp(0.0, 1.0);
                qu.dist(au + d * t)
            })
            .fold(f64::INFINITY, f64::min)
    };
    let strictly_in = |q: Vec2| graph::holds(&plane.links, region, q) && edge_dist(q) > 1e-4;

    let mut stack: Vec<(Bezier, u32)> = ns
        .beziers()
        .iter()
        .filter(|b| b.hi.x >= lo.x && b.lo.x <= hi.x && b.hi.y >= lo.y && b.lo.y <= hi.y)
        .cloned()
        .map(|b| (b, 0))
        .collect();
    let mut pops = 0usize;
    while let Some((b, depth)) = stack.pop() {
        pops += 1;
        if pops > 4_000 {
            break;
        }
        if tangent_cones_separated(&b) {
            continue;
        }
        // Check normals at the patch corners and center that lie strictly inside `region`.
        let mid = (b.lo + b.hi) * 0.5;
        let probes = [
            mid,
            Vec2::new(b.lo.x, b.lo.y),
            Vec2::new(b.hi.x, b.lo.y),
            Vec2::new(b.hi.x, b.hi.y),
            Vec2::new(b.lo.x, b.hi.y),
        ];
        let mut ref_n: Option<Vec3> = None;
        for q in probes {
            if !strictly_in(q) {
                continue;
            }
            let n = normal(q);
            if n.norm() <= 1e-18 {
                continue;
            }
            if let Some(rn) = ref_n {
                if rn.dot(n) < 0.0 {
                    return true;
                }
            } else {
                ref_n = Some(n);
            }
        }
        if depth < 7 {
            for child in b.halves(b.longer_in_u()) {
                if child.hi.x >= lo.x
                    && child.lo.x <= hi.x
                    && child.hi.y >= lo.y
                    && child.lo.y <= hi.y
                {
                    stack.push((child, depth + 1));
                }
            }
        }
    }
    false
}

/// Conservative certificate that `S_u × S_v` cannot vanish anywhere on Bézier patch `b`: returns
/// `true` when the `u`-step and `v`-step control-net tangent cones are strictly separated
/// (Sederberg and Meyers 1988, §4).
fn tangent_cones_separated(b: &Bezier) -> bool {
    let (rows, cols) = b.shape();
    let raw = b.points();
    let pt = |i: usize, j: usize| {
        let q = raw[i * cols + j];
        Vec3::new(q[0] / q[3], q[1] / q[3], q[2] / q[3])
    };
    let mut sum_u = Vec3::ZERO;
    let mut sum_v = Vec3::ZERO;
    for i in 0..rows - 1 {
        for j in 0..cols {
            let d = pt(i + 1, j) - pt(i, j);
            let Some(u) = d.unit() else { return false };
            sum_u += u;
        }
    }
    for i in 0..rows {
        for j in 0..cols - 1 {
            let d = pt(i, j + 1) - pt(i, j);
            let Some(v) = d.unit() else { return false };
            sum_v += v;
        }
    }
    let (Some(au), Some(av)) = (sum_u.unit(), sum_v.unit()) else {
        return false;
    };
    let mut min_cu = 1.0f64;
    for i in 0..rows - 1 {
        for j in 0..cols {
            let Some(u) = (pt(i + 1, j) - pt(i, j)).unit() else {
                return false;
            };
            min_cu = min_cu.min(u.dot(au));
        }
    }
    let mut min_cv = 1.0f64;
    for i in 0..rows {
        for j in 0..cols - 1 {
            let Some(v) = (pt(i, j + 1) - pt(i, j)).unit() else {
                return false;
            };
            min_cv = min_cv.min(v.dot(av));
        }
    }
    if min_cu <= 0.0 || min_cv <= 0.0 {
        return false;
    }
    let au_ang = min_cu.clamp(-1.0, 1.0).acos();
    let av_ang = min_cv.clamp(-1.0, 1.0).acos();
    let theta = au.cross(av).norm().atan2(au.dot(av).abs());
    au_ang + av_ang < theta
}

/// A solved crossing of `c(τ, x) = 0` on a boundary link of `plane`.
#[derive(Clone, Debug)]
struct BoundRoot {
    link: usize,
    seg: usize,
    frac: f64,
    q: Vec2,
    /// The node it lies at, where it lies at an end of its link.
    node: Option<usize>,
}

/// What the search along a side proves, in order along it: a sign the cusp function keeps, or a
/// root, by its index among the plane's; or a side read by sampling, where nothing is proved.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mark {
    Sign(i8),
    Root(usize),
    Gap,
}

/// A planned set of cusp curves to split folded regions of a face's plane.
pub(super) struct CuspPlan {
    chains: Vec<(Vec<Vec2>, BoundRoot, BoundRoot)>,
    curves: Vec<(Point3, Point3, crate::geom::Curve, (f64, f64))>,
}

/// Solves all cusp curves `(P_τ × P_x)·n = 0` crossing kept regions of `plane`, fitting their 3D
/// curves without mutating `ctx`. Returns `None` when no kept region holds a cusp curve.
pub(super) fn plan(
    ctx: &Ctx,
    map: &CharMap,
    plane: &Plane,
    regions: &[Region],
    removed: &[bool],
) -> Result<Option<CuspPlan>> {
    let sheet = Sheet::new(map);
    let ((blo, bhi), len) = (map.bounds(), sheet.len);
    if sheet
        .d1(Vec2::new(0.5 * (blo.x + bhi.x), sheet.lo.y + 0.5 * len.y))
        .is_none()
    {
        return Ok(None);
    }
    // Clamp the plane's first coordinate a hair inside an end on a held span end, where `uv_jet`
    // is degenerate (L'Hôpital limit).
    let (held, eps) = (map.held(), 1e-7 * (bhi.x - blo.x));
    let tau_lo = blo.x + if held.0 { eps } else { 0.0 };
    let tau_hi = bhi.x - if held.1 { eps } else { 0.0 };
    let clamp_q = |q: Vec2| Vec2::new(q.x.clamp(tau_lo, tau_hi), q.y);
    let cusp_at = |q: Vec2| sheet.cusp(clamp_q(q));

    let kept_links: BTreeSet<usize> = regions
        .iter()
        .enumerate()
        .filter(|&(r, _)| !removed[r])
        .flat_map(|(_, reg)| reg.loops.iter().flatten().map(|&(k, _)| k))
        .collect();
    if kept_links.is_empty() {
        return Ok(None);
    }

    let scale = plane.scale();
    let unit = |d: Vec2| Vec2::new(d.x / scale.x, d.y / scale.y).norm();

    // Scale-invariant sign in normalized `[0, 1]^2` coordinates for a sampled side; points within
    // the `1e-12` continuation settling budget of `c = 0` (such as swallowtail corners) read as
    // zero rather than taking a sign from floating-point rounding.
    let cusp_sign = |c: f64, g: [f64; 2]| -> i8 {
        if c.abs() <= 1e-12 * g[0].hypot(g[1]) {
            0
        } else if c > 0.0 {
            1
        } else {
            -1
        }
    };

    // 1. Every root of the cusp function along the sides of kept regions. Along a side whose
    // points are it exactly ([`Plane::exact`]), each root is proved and so is the sign between
    // ([`super::roots`]). Along a side that is a curve its points sample, a grazing curve or a
    // double curve, the cusp function is read in floating point at each point and its roots
    // bisected between points of opposite sign: a sampled decision, not a proved one, as the
    // straight segments between are not the side. A root at a side's end is its node's, found
    // once and shared by the sides that meet there; one at a bend of a side, its bend's.
    let mut roots: Vec<BoundRoot> = Vec::new();
    let mut link_signs: BTreeMap<usize, (bool, bool)> = BTreeMap::new();
    // Along each side, in order: the signs the cusp function keeps and the roots between, proved;
    // a sampled side is a gap.
    let mut along: BTreeMap<usize, Vec<Mark>> = BTreeMap::new();
    let mut at_node: BTreeMap<usize, usize> = BTreeMap::new();
    for &k in &kept_links {
        let link = &plane.links[k];
        let pts = &link.pts;
        if pts.len() < 2 {
            continue;
        }
        let last = pts.len() - 1;
        let mut at_bend: BTreeMap<usize, usize> = BTreeMap::new();
        // The root at bend `j` of the side, one for each node or bend.
        let mut at_vertex = |roots: &mut Vec<BoundRoot>, j: usize| -> usize {
            let node = if j == 0 {
                Some(link.a)
            } else if j == last {
                Some(link.b)
            } else {
                None
            };
            let known = match node {
                Some(n) => at_node.get(&n),
                None => at_bend.get(&j),
            };
            if let Some(&r) = known {
                return r;
            }
            let (seg, frac) = if j < last { (j, 0.0) } else { (j - 1, 1.0) };
            roots.push(BoundRoot {
                link: k,
                seg,
                frac,
                q: pts[j],
                node,
            });
            let r = roots.len() - 1;
            match node {
                Some(n) => at_node.insert(n, r),
                None => at_bend.insert(j, r),
            };
            r
        };
        let mut sign_of = |k: usize, sign: i8| {
            if sign != 0 {
                let entry = link_signs.entry(k).or_insert((false, false));
                if sign > 0 {
                    entry.0 = true;
                } else {
                    entry.1 = true;
                }
            }
        };
        if !plane.exact[k] {
            along.insert(k, vec![Mark::Gap]);
            let sgns: Vec<Option<i8>> = pts
                .iter()
                .map(|&q| cusp_at(q).map(|(c, g)| cusp_sign(c, g)))
                .collect();
            for (j, &s) in sgns.iter().enumerate() {
                if let Some(s) = s {
                    sign_of(k, s);
                    if s == 0 {
                        at_vertex(&mut roots, j);
                    }
                }
            }
            for i in 0..last {
                let (Some(s0), Some(s1)) = (sgns[i], sgns[i + 1]) else {
                    continue;
                };
                if s0 * s1 >= 0 {
                    continue;
                }
                let (mut lo, mut hi, pos) = (0.0f64, 1.0f64, s0 > 0);
                for _ in 0..56 {
                    let m = 0.5 * (lo + hi);
                    let Some((cm, _)) = cusp_at(pts[i].lerp(pts[i + 1], m)) else {
                        break;
                    };
                    if (cm >= 0.0) == pos {
                        lo = m;
                    } else {
                        hi = m;
                    }
                }
                let f = 0.5 * (lo + hi);
                roots.push(BoundRoot {
                    link: k,
                    seg: i,
                    frac: f,
                    q: pts[i].lerp(pts[i + 1], f),
                    node: None,
                });
            }
            continue;
        }
        let mut marks: Vec<Mark> = Vec::new();
        for i in 0..last {
            for event in on_segment(map, pts[i], pts[i + 1])? {
                let index = match event {
                    Event::Sign(sign) => {
                        sign_of(k, sign);
                        if marks.last() != Some(&Mark::Sign(sign)) {
                            marks.push(Mark::Sign(sign));
                        }
                        continue;
                    }
                    Event::Root(0.0) => at_vertex(&mut roots, i),
                    Event::Root(1.0) => at_vertex(&mut roots, i + 1),
                    Event::Root(at) => {
                        roots.push(BoundRoot {
                            link: k,
                            seg: i,
                            frac: at,
                            q: pts[i].lerp(pts[i + 1], at),
                            node: None,
                        });
                        roots.len() - 1
                    }
                };
                if marks.last() != Some(&Mark::Root(index)) {
                    marks.push(Mark::Root(index));
                }
            }
        }
        along.insert(k, marks);
    }

    // Round each loop of each kept region, between two proved signs with only proved sides
    // between, the cusp function changes sign at each root inside a side, and at a root at a node
    // exactly where the signs either side of it differ once the roots inside sides between are
    // counted: there a cusp curve crosses the loop; where they agree it only touches it at the
    // corner, and no chain leaves from there into the region. A node root next to a sampled side
    // may start a chain. Signs that change with no root between, or two roots at nodes with no
    // proved sign between, are an internal error and a refusal: either would leave a fold uncut
    // or cut one where there is none.
    let mut touches: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); regions.len()];
    for (ri, region) in regions.iter().enumerate() {
        if removed[ri] {
            continue;
        }
        for (li, lp) in region.loops.iter().enumerate() {
            let mut walk: Vec<Mark> = Vec::new();
            for &(k, forward) in lp {
                let Some(marks) = along.get(&k) else {
                    continue;
                };
                let ordered: Vec<Mark> = if forward {
                    marks.clone()
                } else {
                    marks.iter().rev().copied().collect()
                };
                for m in ordered {
                    if walk.last() != Some(&m) || m == Mark::Gap {
                        walk.push(m);
                    }
                }
            }
            if walk.len() > 1 && walk.first() == walk.last() && walk[0] != Mark::Gap {
                walk.pop();
            }
            let Some(start) = walk.iter().position(|m| matches!(m, Mark::Sign(_))) else {
                continue;
            };
            let Mark::Sign(mut sign) = walk[start] else {
                unreachable!("a sign");
            };
            let (mut flips, mut corners, mut gap) = (0usize, Vec::new(), false);
            for step in 1..=walk.len() {
                match walk[(start + step) % walk.len()] {
                    Mark::Gap => gap = true,
                    Mark::Root(r) if roots[r].node.is_some() => corners.push(r),
                    Mark::Root(_) => flips += 1,
                    Mark::Sign(s) => {
                        let change = (flips % 2 == 1) != (s != sign);
                        match corners.as_slice() {
                            _ if gap => {}
                            [] if change => {
                                let why = format!(
                                    "the cusp function's proved signs and roots round loop {li} \
                                     of region {ri} of a face's plane disagree: {flips} roots \
                                     between signs {sign} and {s}"
                                );
                                // Tests fail here, not on whatever path a sweep takes next.
                                if cfg!(test) {
                                    panic!("{why}");
                                }
                                return Err(crate::Error::Numerical(why));
                            }
                            [] => {}
                            &[r] => {
                                if !change {
                                    touches[ri].insert(r);
                                }
                            }
                            _ => {
                                return Err(crate::Error::Unsupported(format!(
                                    "cusp curves meet the corners of loop {li} of region {ri} of \
                                     a face's plane with no side between them proved of one sign"
                                )));
                            }
                        }
                        (sign, flips, gap) = (s, 0, false);
                        corners.clear();
                    }
                }
            }
        }
    }

    if roots.is_empty() {
        return Ok(None);
    }

    // 2. For each kept region, trace cusp chains entering from its boundary roots via exact
    // predictor-corrector continuation (`tails::follow`) until they exit the region.
    let edge_sys = |z: &[f64; 2]| {
        let (c, g) = cusp_at(sheet.at(*z))?;
        Some((vec![c], vec![g]))
    };
    let mut chains: Vec<(Vec<Vec2>, BoundRoot, BoundRoot)> = Vec::new();

    for (ri, region) in regions.iter().enumerate() {
        if removed[ri] {
            continue;
        }
        let reg_links: BTreeSet<usize> = region.loops.iter().flatten().map(|&(k, _)| k).collect();
        // A regular cusp arc splitting `region` must separate opposite signs of `c` on its
        // boundary; a region touching `c = 0` only from one side (as at a swallowtail) has no
        // fold inside it.
        let (mut has_pos, mut has_neg) = (false, false);
        for &k in &reg_links {
            if let Some(&(p, n)) = link_signs.get(&k) {
                has_pos |= p;
                has_neg |= n;
            }
        }
        if !(has_pos && has_neg) {
            continue;
        }
        // The region's roots: those on its sides, and those at nodes its sides meet at.
        let reg_nodes: BTreeSet<usize> = reg_links
            .iter()
            .flat_map(|&k| [plane.links[k].a, plane.links[k].b])
            .collect();
        let reg_root_idxs: Vec<usize> = (0..roots.len())
            .filter(|&i| match roots[i].node {
                Some(n) => reg_nodes.contains(&n) && !touches[ri].contains(&i),
                None => reg_links.contains(&roots[i].link),
            })
            .collect();
        if reg_root_idxs.len() < 2 {
            continue;
        }
        let mut used_roots: Vec<bool> = vec![false; reg_root_idxs.len()];
        let reg_segs: Vec<(Vec2, Vec2)> = reg_links
            .iter()
            .flat_map(|&k| plane.links[k].pts.windows(2).map(|w| (w[0], w[1])))
            .collect();
        let on_boundary = |q: Vec2| {
            let u = |p: Vec2| Vec2::new(p.x / scale.x, p.y / scale.y);
            let qu = u(q);
            reg_segs.iter().any(|&(a, b)| {
                let au = u(a);
                let d = u(b) - au;
                let t = ((qu - au).dot(d) / d.dot(d).max(1e-300)).clamp(0.0, 1.0);
                qu.dist(au + d * t) <= 1e-9
            })
        };

        for (local_start, &start_idx) in reg_root_idxs.iter().enumerate() {
            if used_roots[local_start] {
                continue;
            }
            let r0 = &roots[start_idx];
            let z0 = sheet.scaled(r0.q);
            let Some(t_base) = tails::tangent(&edge_sys, &z0, &[1.0, 0.0]) else {
                continue;
            };
            let h = 2e-3;
            let mut dir_in = None;
            for sign in [1.0, -1.0] {
                let d = [t_base[0] * sign, t_base[1] * sign];
                let mut probe = h;
                for _ in 0..6 {
                    let guess = [z0[0] + probe * d[0], z0[1] + probe * d[1]];
                    if let Some(z1) = tails::settle(&edge_sys, guess, &d)
                        && graph::holds(&plane.links, region, sheet.at(z1))
                    {
                        dir_in = Some(d);
                        break;
                    }
                    probe *= 0.25;
                }
                if dir_in.is_some() {
                    break;
                }
            }
            let Some(dir) = dir_in else {
                continue;
            };
            let Some(raw_zs) = tails::follow(&edge_sys, z0, dir, h, 20_000, &mut |z| {
                let q = sheet.at(*z);
                if z[0] < -1e-4 || z[0] > 1.0 + 1e-4 || !graph::holds(&plane.links, region, q) {
                    Step::Stop
                } else {
                    Step::On
                }
            }) else {
                continue;
            };
            if raw_zs.len() < 2 {
                continue;
            }
            // A cusp edge that keeps within [`fins::ALONG`] of an end line lies along the sheet's
            // line there, as the fins read it, and splits nothing.
            if raw_zs.iter().all(|z| z[0] <= fins::ALONG)
                || raw_zs.iter().all(|z| z[0] >= 1.0 - fins::ALONG)
            {
                continue;
            }
            let n = raw_zs.len();
            let mut z_in = raw_zs[n - 2];
            let mut z_out = raw_zs[n - 1];
            let seg_d = [z_out[0] - z_in[0], z_out[1] - z_in[1]];
            let seg_len = seg_d[0].hypot(seg_d[1]).max(1e-300);
            let seg_u = [seg_d[0] / seg_len, seg_d[1] / seg_len];
            for _ in 0..48 {
                let zm = [0.5 * (z_in[0] + z_out[0]), 0.5 * (z_in[1] + z_out[1])];
                let zm = tails::settle(&edge_sys, zm, &seg_u).unwrap_or(zm);
                if graph::holds(&plane.links, region, sheet.at(zm)) {
                    z_in = zm;
                } else {
                    z_out = zm;
                }
            }
            let q_exit = sheet.at([0.5 * (z_in[0] + z_out[0]), 0.5 * (z_in[1] + z_out[1])]);

            let exit_match = reg_root_idxs
                .iter()
                .enumerate()
                .filter(|&(lj, _)| lj != local_start && !used_roots[lj])
                .map(|(lj, &j)| (lj, j, unit(roots[j].q - q_exit)))
                .min_by(|a, b| a.2.total_cmp(&b.2))
                .filter(|&(_, _, d)| d <= 2e-2);
            let Some((local_end, end_idx, _)) = exit_match else {
                continue;
            };

            let r1 = &roots[end_idx];

            let mut chain: Vec<Vec2> = raw_zs[..n - 1].iter().map(|z| sheet.at(*z)).collect();
            chain[0] = r0.q;
            if chain.last().is_some_and(|&last| unit(last - r1.q) <= 1e-6) {
                let last_i = chain.len() - 1;
                chain[last_i] = r1.q;
            } else {
                chain.push(r1.q);
            }
            if chain.len() < 2 || unit(chain[0] - *chain.last().unwrap()) <= 1e-5 {
                continue;
            }
            // Reject a degenerate chain that lies on the region's boundary instead of cutting
            // across its interior, which would introduce a coincident parallel link.
            let q_mid = if chain.len() >= 3 {
                chain[chain.len() / 2]
            } else {
                let mid = (chain[0] + chain[1]) * 0.5;
                let d = chain[1] - chain[0];
                let dz = [d.x / len.x, d.y / len.y];
                let dn = dz[0].hypot(dz[1]).max(1e-300);
                let du = [dz[0] / dn, dz[1] / dn];
                tails::settle(&edge_sys, sheet.scaled(mid), &du).map_or(mid, |z| sheet.at(z))
            };
            if !graph::holds(&plane.links, region, q_mid) || on_boundary(q_mid) {
                continue;
            }
            used_roots[local_start] = true;
            used_roots[local_end] = true;
            chains.push((chain, r0.clone(), r1.clone()));
        }
    }

    if chains.is_empty() {
        return Ok(None);
    }

    let place = |q: Vec2| -> Point3 {
        let p = map.point_at(q).unwrap_or(Point3::ZERO);
        ctx.pose(map.tau(q)).point(p)
    };
    let snap_end = |br: &BoundRoot| -> Point3 {
        let link = &plane.links[br.link];
        let a_uv = plane.nodes[link.a];
        let b_uv = plane.nodes[link.b];
        if unit(br.q - a_uv) <= 1e-5
            && let Some(v) = plane.ids[link.a]
        {
            return ctx.pool[v];
        }
        if unit(br.q - b_uv) <= 1e-5
            && let Some(v) = plane.ids[link.b]
        {
            return ctx.pool[v];
        }
        let p_raw = place(br.q);
        let base_pid = match plane.along[br.link] {
            Along::Piece(pid, _) | Along::Line { piece: pid, .. } => pid,
        };
        let mut best: Option<(f64, Point3)> = None;
        for leaf in fins::leaves(ctx, base_pid) {
            let pg = &ctx.pieces[leaf];
            let Some(ref c) = pg.curve else { continue };
            let (lo, hi) = (pg.range.0.min(pg.range.1), pg.range.0.max(pg.range.1));
            let t = c.project(p_raw, lo, hi);
            let q3 = c.eval(t);
            let d = q3.dist(p_raw);
            if best.is_none_or(|b| d < b.0) {
                best = Some((d, q3));
            }
        }
        best.map_or(p_raw, |b| b.1)
    };

    let mut curves = Vec::with_capacity(chains.len());
    for (chain, r0, r1) in &chains {
        let p0 = snap_end(r0);
        let p1 = snap_end(r1);
        let mut lens = vec![0.0f64];
        for w in chain.windows(2) {
            lens.push(lens[lens.len() - 1] + unit(w[1] - w[0]));
        }
        let total = lens[lens.len() - 1].max(1e-300);
        let exact_p = |s: f64| -> Point3 {
            if s <= 0.0 {
                return p0;
            }
            if s >= 1.0 {
                return p1;
            }
            let x = s * total;
            let i = lens.partition_point(|&l| l <= x).clamp(1, chain.len() - 1);
            let f = ((x - lens[i - 1]) / (lens[i] - lens[i - 1]).max(1e-300)).clamp(0.0, 1.0);
            let q = chain[i - 1].lerp(chain[i], f);
            let d = chain[i] - chain[i - 1];
            let dir_z = [d.x / len.x, d.y / len.y];
            let dn = dir_z[0].hypot(dir_z[1]).max(1e-300);
            let dir_u = [dir_z[0] / dn, dir_z[1] / dn];
            let z = tails::settle(&edge_sys, sheet.scaled(q), &dir_u).unwrap_or(sheet.scaled(q));
            place(sheet.at(z))
        };
        let (curve, range) = fit_exact(&exact_p, (0.0, 1.0), (p0, p1), ctx.size)?;
        curves.push((p0, p1, curve, range));
    }

    Ok(Some(CuspPlan { chains, curves }))
}

/// Applies a [`CuspPlan`] to `ctx` (splitting boundary pieces in `ctx.pieces` / `ctx.subs` and
/// adding fitted cusp pieces) and to `plane` (replacing split links and adding cusp links).
pub(super) fn apply(ctx: &mut Ctx, plane: &mut Plane, plan: CuspPlan, period: Option<f64>) -> bool {
    let scale = plane.scale();
    let unit = |d: Vec2| Vec2::new(d.x / scale.x, d.y / scale.y).norm();
    let CuspPlan { chains, curves } = plan;

    let mut end_verts: Vec<(Option<usize>, Option<usize>)> = vec![(None, None); chains.len()];
    let mut piece_splits: BTreeMap<usize, Vec<(f64, usize, Vec2)>> = BTreeMap::new();
    let mut link_splits: BTreeMap<usize, Vec<(usize, f64, usize, Vec2)>> = BTreeMap::new();
    let mut new_verts: Vec<(Point3, usize)> = Vec::new();

    for (ci, ((_, r0, r1), (p0, p1, _, _))) in chains.iter().zip(&curves).enumerate() {
        for (is_end, br, p_end) in [(false, r0, *p0), (true, r1, *p1)] {
            let link = &plane.links[br.link];
            let a_uv = plane.nodes[link.a];
            let b_uv = plane.nodes[link.b];
            let existing = if unit(br.q - a_uv) <= 1e-5 {
                plane.ids[link.a]
            } else if unit(br.q - b_uv) <= 1e-5 {
                plane.ids[link.b]
            } else {
                None
            };
            let vid = if let Some(v) = existing {
                v
            } else {
                let base_pid = match plane.along[br.link] {
                    Along::Piece(pid, _) | Along::Line { piece: pid, .. } => pid,
                };
                let mut best: Option<(f64, usize, f64, Point3)> = None;
                for leaf in fins::leaves(ctx, base_pid) {
                    let pg = &ctx.pieces[leaf];
                    let Some(ref c) = pg.curve else { continue };
                    let (lo, hi) = (pg.range.0.min(pg.range.1), pg.range.0.max(pg.range.1));
                    let t = c.project(p_end, lo, hi);
                    let q3 = c.eval(t);
                    let d = q3.dist(p_end);
                    if best.is_none_or(|b| d < b.0) {
                        best = Some((d, leaf, t, q3));
                    }
                }
                let Some((_, leaf, t, p_on)) = best else {
                    continue;
                };
                let pg = &ctx.pieces[leaf];
                let span_p = (pg.range.1 - pg.range.0).abs();
                if (t - pg.range.0).abs() <= 1e-9 * span_p {
                    pg.v0
                } else if (t - pg.range.1).abs() <= 1e-9 * span_p {
                    pg.v1
                } else {
                    let vid = if let Some(&(_, v)) = new_verts
                        .iter()
                        .find(|&&(q, _)| q.dist(p_on) <= tol::LINEAR)
                    {
                        v
                    } else {
                        let v = ctx.vertex(p_on);
                        new_verts.push((p_on, v));
                        piece_splits.entry(leaf).or_default().push((t, v, br.q));
                        v
                    };
                    link_splits
                        .entry(br.link)
                        .or_default()
                        .push((br.seg, br.frac, vid, br.q));
                    vid
                }
            };
            if is_end {
                end_verts[ci].1 = Some(vid);
            } else {
                end_verts[ci].0 = Some(vid);
            }
        }
    }

    for (q, mut list) in piece_splits {
        let pg = ctx.pieces[q].clone();
        let forward = pg.range.1 >= pg.range.0;
        list.sort_by(|a, b| {
            if forward {
                a.0.total_cmp(&b.0)
            } else {
                b.0.total_cmp(&a.0)
            }
        });
        list.dedup_by(|a, b| a.1 == b.1);
        // Each part keeps the piece's curve in the plane, cut where the split lies on it there.
        let image = ctx.images.get(&q).cloned();
        let on_image = |at: Option<Vec2>| {
            let (_, c, r, _) = image.as_ref()?;
            Some(match at {
                Some(at) => {
                    crate::boolean::csi::curve_distance(c, *r, Point3::new(at.x, at.y, 0.0)).1
                }
                None => r.1,
            })
        };
        let mut subs = Vec::new();
        let mut from = (pg.range.0, pg.v0, image.as_ref().map(|i| i.2.0));
        let last = (pg.range.1, pg.v1, None);
        for (t, v, at) in list
            .into_iter()
            .map(|(t, v, q)| (t, v, Some(q)))
            .chain(std::iter::once(last))
        {
            ctx.pieces.push(PieceGeom {
                curve: pg.curve.clone(),
                range: (from.0, t),
                v0: from.1,
                v1: v,
                tol: pg.tol,
            });
            let sub = ctx.pieces.len() - 1;
            subs.push(sub);
            let s = on_image(at);
            if let (Some((e, c, _, pad)), Some(s0), Some(s1)) = (&image, from.2, s) {
                ctx.images.insert(sub, (*e, c.clone(), (s0, s1), *pad));
            }
            from = (t, v, s);
        }
        ctx.subs.insert(q, subs);
    }

    let mut new_links: Vec<(Link, Along)> = Vec::new();
    for k in 0..plane.links.len() {
        let Some(mut cuts) = link_splits.remove(&k) else {
            new_links.push((plane.links[k].clone(), plane.along[k]));
            continue;
        };
        cuts.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        cuts.dedup_by(|a, b| a.2 == b.2);
        let link = plane.links[k].clone();
        let along_k = plane.along[k];
        let (base_pid, forward) = match along_k {
            Along::Piece(pid, f) => (pid, f),
            Along::Line { piece, .. } => (piece, true),
        };
        let mut leaf_pids = fins::leaves(ctx, base_pid);
        if !forward {
            leaf_pids.reverse();
        }
        let seg_polys = split_link_by_pos(&link.pts, &cuts, scale);
        let mut node_seq = Vec::with_capacity(cuts.len() + 2);
        node_seq.push(link.a);
        for &(_, _, vid, q) in &cuts {
            node_seq.push(plane.node(q, Some(vid)));
        }
        node_seq.push(link.b);
        let _ = period;
        if seg_polys.len() == leaf_pids.len() {
            for (i, poly) in seg_polys.into_iter().enumerate() {
                let sub_along = match along_k {
                    Along::Piece(_, f) => Along::Piece(leaf_pids[i], f),
                    Along::Line { origin, dir, .. } => Along::Line {
                        piece: leaf_pids[i],
                        origin,
                        dir,
                    },
                };
                new_links.push((
                    Link {
                        a: node_seq[i],
                        b: node_seq[i + 1],
                        pts: poly,
                    },
                    sub_along,
                ));
            }
        } else {
            for (i, poly) in seg_polys.into_iter().enumerate() {
                let va = plane.ids[node_seq[i]];
                let vb = plane.ids[node_seq[i + 1]];
                let matched = leaf_pids.iter().copied().find(|&pid| {
                    let pg = &ctx.pieces[pid];
                    (Some(pg.v0) == va && Some(pg.v1) == vb)
                        || (Some(pg.v1) == va && Some(pg.v0) == vb)
                });
                let pid = matched.unwrap_or(base_pid);
                let sub_along = match along_k {
                    Along::Piece(_, f) => Along::Piece(pid, f),
                    Along::Line { origin, dir, .. } => Along::Line {
                        piece: pid,
                        origin,
                        dir,
                    },
                };
                new_links.push((
                    Link {
                        a: node_seq[i],
                        b: node_seq[i + 1],
                        pts: poly,
                    },
                    sub_along,
                ));
            }
        }
    }
    plane.links = new_links.iter().map(|(l, _)| l.clone()).collect();
    plane.along = new_links.iter().map(|(_, a)| *a).collect();

    let mut added = false;
    for (ci, ((chain, _, _), (_, _, curve, range))) in chains.into_iter().zip(curves).enumerate() {
        let (Some(v0), Some(v1)) = end_verts[ci] else {
            continue;
        };
        if v0 == v1 {
            continue;
        }
        ctx.pieces.push(PieceGeom {
            curve: Some(Rc::new(curve)),
            range,
            v0,
            v1,
            tol: tol::LINEAR,
        });
        let cusp_pid = ctx.pieces.len() - 1;
        let na = plane.node(chain[0], Some(v0));
        let nb = plane.node(*chain.last().unwrap(), Some(v1));
        plane.link(na, nb, chain, Along::Piece(cusp_pid, true));
        added = true;
    }
    added
}

/// Splits a link polyline `pts` at ordered `(seg, frac, vid, q)` cuts.
fn split_link_by_pos(
    pts: &[Vec2],
    cuts: &[(usize, f64, usize, Vec2)],
    scale: Vec2,
) -> Vec<Vec<Vec2>> {
    let unit = |d: Vec2| Vec2::new(d.x / scale.x, d.y / scale.y).norm();
    let mut out = Vec::with_capacity(cuts.len() + 1);
    let mut cur = vec![pts[0]];
    let mut k = 0usize;
    for i in 0..pts.len() - 1 {
        while k < cuts.len() && cuts[k].0 == i {
            let p = cuts[k].3;
            if cur.last().is_none_or(|&q| unit(q - p) > 1e-12) {
                cur.push(p);
            }
            if cur.len() < 2 {
                cur.push(p);
            }
            out.push(cur);
            cur = vec![p];
            k += 1;
        }
        let b = pts[i + 1];
        if cur.last().is_none_or(|&q| unit(q - b) > 1e-12) {
            cur.push(b);
        }
    }
    if cur.len() < 2 {
        cur.push(*pts.last().unwrap());
    }
    out.push(cur);
    out
}
