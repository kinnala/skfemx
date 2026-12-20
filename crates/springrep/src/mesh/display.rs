//! What a viewer draws: each face meshed as its own triangles, with the exact surface's normal at
//! every node, and the solid's edges as polylines. Faces share no nodes, so shading is smooth
//! within a face and creased where two faces meet. At a pole or an apex each triangle has its own
//! node, so a cone shades along each ruling up to its point. Faces come in the order of the
//! solid's shells, the order the STEP writer writes them. Each edge comes with the faces it joins,
//! the range of the angle between their normals along it, and whether they lie on one surface, so
//! a viewer chooses which edges are creases; seams are listed apart, and poles are left out.
//!
//! [`glb`] packs the faces as one binary glTF mesh in millimetres, z up: `POSITION`, `NORMAL`, a
//! `_FACE` attribute holding each node's face index, the triangles, and `COLOR_0` when each face
//! is given a colour. [`glb_with_edges`] adds the edges as a primitive of lines, each node with
//! its edge's index as `_EDGE` into a table of the edges' faces, turns and splits in the mesh's
//! `extras`, and the seams and split edges as lines of their own.

use crate::hash::HashMap;
use std::collections::BTreeMap;

use super::{MeshOptions, edge_params, plain, tessellate_placed};
use crate::{
    Error, Result,
    boolean::same_domain,
    ctx::Ctx,
    math::{Point3, Vec3},
    tol,
    topo::{Brep, CoedgeId, EdgeId, FaceId},
};

/// The face mesh's largest distance from the surface, in mm.
pub const DEFLECTION_MM: f64 = 0.03;
/// The face mesh's largest turn of the normal across a triangle, in radians.
pub const ANGLE: f64 = 0.2;
/// The edge polylines' largest distance from their curves, in mm.
pub const EDGE_DEFLECTION_MM: f64 = 0.005;

/// One face as drawn: its nodes, their normals, and its triangles over them.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct Face {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

/// A solid as drawn.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct Display {
    pub faces: Vec<Face>,
    /// The face of the solid each of `faces` draws, in the solid passed in: after an edit the ids
    /// name other faces or none.
    pub ids: Vec<FaceId>,
    /// Each edge between faces as a polyline.
    pub edges: Vec<Vec<Point3>>,
    /// The edge of the solid each of `edges` draws, in the solid passed in, as `ids` is.
    pub edge_ids: Vec<EdgeId>,
    /// For each edge, the indices in `faces` of the faces it joins, one for each use.
    pub edge_faces: Vec<Vec<usize>>,
    /// For each edge between two distinct faces, the least and greatest signed angle between
    /// their outward normals over its points, in radians, positive where the edge is convex.
    pub edge_turns: Vec<Option<[f64; 2]>>,
    /// For each edge, whether its two faces lie on one surface: an edge only a split made.
    pub edge_split: Vec<bool>,
    /// Where a face meets itself, as polylines.
    pub seams: Vec<Vec<Point3>>,
}

/// The faces in the order of the solid's shells.
fn shell_order(b: &Brep) -> Vec<FaceId> {
    let mut out = Vec::new();
    for s in b.solid_ids() {
        for &sh in &b.solid(s).shells {
            out.extend(b.shell(sh).faces.iter().copied());
        }
    }
    out
}

fn f32s(p: Point3) -> [f32; 3] {
    [p.x as f32, p.y as f32, p.z as f32]
}

/// How finely [`display_with`] draws a solid. The default draws as [`display`] does.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct DisplayOptions {
    /// The faces' mesh.
    pub faces: MeshOptions,
    /// The polylines of the edges and seams.
    pub edges: MeshOptions,
}

impl DisplayOptions {
    /// These options with [`faces`](DisplayOptions::faces) set to `faces`.
    pub const fn faces(self, faces: MeshOptions) -> DisplayOptions {
        DisplayOptions { faces, ..self }
    }

    /// These options with [`edges`](DisplayOptions::edges) set to `edges`.
    pub const fn edges(self, edges: MeshOptions) -> DisplayOptions {
        DisplayOptions { edges, ..self }
    }
}

impl Default for DisplayOptions {
    fn default() -> DisplayOptions {
        DisplayOptions {
            faces: MeshOptions::new(DEFLECTION_MM, ANGLE),
            edges: MeshOptions::new(EDGE_DEFLECTION_MM, ANGLE),
        }
    }
}

/// `b` as a viewer draws it.
pub fn display(b: &Brep) -> Result<Display> {
    display_with(b, &DisplayOptions::default())
}

/// `b` as a viewer draws it, its faces within `linear` mm of the surface and its edges within
/// `edge_linear` mm of their curves, each turning by at most [`ANGLE`] across a piece.
/// [`display_with`] sets the turn as well.
pub fn display_within(b: &Brep, linear: f64, edge_linear: f64) -> Result<Display> {
    let options = DisplayOptions::default()
        .faces(MeshOptions::new(linear, ANGLE))
        .edges(MeshOptions::new(edge_linear, ANGLE));
    display_with(b, &options)
}

/// `b` as a viewer draws it, its faces meshed and its edges sampled as `options` say.
pub fn display_with(b: &Brep, options: &DisplayOptions) -> Result<Display> {
    let positive = |x: f64| x > 0.0 && x.is_finite();
    let edges = options.edges;
    if !positive(edges.linear) || !positive(edges.angular) {
        return Err(Error::InvalidInput(format!(
            "display edge deflections must be positive and finite: linear {}, angular {}",
            edges.linear, edges.angular
        )));
    }
    // Each triangle's corners come with their parameters on its face, the points its mesh was made
    // from: found on the surface again, a point of a face that winds many times over its patch
    // costs a search of the whole patch, and can land on another sheet of it.
    let threads = if plain(b) { 1 } else { usize::MAX };
    let (mesh, placed) = tessellate_placed(&Ctx::NONE, threads, b, &options.faces)?;
    let ranges: HashMap<FaceId, std::ops::Range<usize>> = mesh.faces.iter().cloned().collect();
    let order = shell_order(b);
    let index: HashMap<FaceId, usize> = order.iter().enumerate().map(|(k, &f)| (f, k)).collect();
    let mut faces = Vec::with_capacity(order.len());
    for &f in &order {
        let face = b.face(f);
        let mut out = Face::default();
        let mut local: BTreeMap<u32, u32> = BTreeMap::new();
        for i in ranges.get(&f).cloned().unwrap_or_default() {
            let (tri, at) = (mesh.triangles[i], placed[i]);
            let mut t = [0u32; 3];
            for (k, &g) in tri.iter().enumerate() {
                let p = mesh.positions[g as usize];
                let uv = at[k];
                let (_, su, sv) = face.surface.d1(uv.x, uv.y);
                let outward = |u: f64, v: f64| {
                    let n = face.surface.normal(u, v);
                    f32s(if face.reversed { -n } else { n })
                };
                // At a pole or an apex one parameter moves the point nowhere, and the normal can
                // turn with the other: there the triangle takes its own node, with the normal
                // along the triangle's middle, at the far side's midpoint's parameter.
                if su.norm() <= tol::LINEAR || sv.norm() <= tol::LINEAR {
                    let mid = (at[(k + 1) % 3] + at[(k + 2) % 3]) * 0.5;
                    let n = if su.norm() <= sv.norm() {
                        // From the triangle's side of the pole: where a meridian crosses the
                        // axis there, the surface's other half lies past it.
                        let n = face.surface.normal_from(mid.x, uv.y, mid);
                        f32s(if face.reversed { -n } else { n })
                    } else {
                        outward(uv.x, mid.y)
                    };
                    out.positions.push(f32s(p));
                    out.normals.push(n);
                    t[k] = (out.positions.len() - 1) as u32;
                    continue;
                }
                t[k] = *local.entry(g).or_insert_with(|| {
                    out.positions.push(f32s(p));
                    out.normals.push(outward(uv.x, uv.y));
                    (out.positions.len() - 1) as u32
                });
            }
            out.triangles.push(t);
        }
        faces.push(out);
    }
    // Each use of an edge: the face, and whether its coedge runs against the edge.
    let mut uses: HashMap<EdgeId, Vec<(FaceId, bool)>> = HashMap::default();
    let mut coedges: HashMap<(EdgeId, FaceId), CoedgeId> = HashMap::default();
    for f in b.face_ids() {
        for &lp in &b.face(f).loops {
            for &co in &b.lp(lp).coedges {
                let c = b.coedge(co);
                uses.entry(c.edge).or_default().push((f, c.reversed));
                coedges.entry((c.edge, f)).or_insert(co);
            }
        }
    }
    // A face's outward normal at each of an edge's samples, from its coedge's parameters there.
    let outward = |e: EdgeId, f: FaceId, ts: &[f64]| -> Vec<Option<Vec3>> {
        let face = b.face(f);
        b.coedge_uvs(coedges[&(e, f)], ts)
            .into_iter()
            .map(|uv| {
                let (_, su, sv) = face.surface.d1(uv.x, uv.y);
                if su.norm() <= tol::LINEAR || sv.norm() <= tol::LINEAR {
                    return None;
                }
                let n = face.surface.normal(uv.x, uv.y);
                Some(if face.reversed { -n } else { n })
            })
            .collect()
    };
    let mut out = Display {
        faces,
        ids: order,
        ..Default::default()
    };
    for e in b.edge_ids() {
        let x = b.edge(e);
        let Some(curve) = &x.curve else { continue };
        let used = uses.get(&e).cloned().unwrap_or_default();
        let ts = edge_params(curve, x.range.0, x.range.1, &edges);
        let points: Vec<Point3> = ts.iter().map(|&t| curve.eval(t)).collect();
        let pair = match used[..] {
            [(f, _), (g, _)] if f == g => {
                out.seams.push(points);
                continue;
            }
            [(f, against), (g, _)] => Some((f, g, against)),
            _ => None,
        };
        // A loop runs with its face on the left seen from outside, so along the first face's
        // coedge the normals of a convex edge turn about the tangent by the right-hand rule.
        let turn = pair.and_then(|(f, g, against)| {
            let mut range: Option<[f64; 2]> = None;
            let (nf, ng) = (outward(e, f, &ts), outward(e, g, &ts));
            for ((&t, n), m) in ts.iter().zip(nf).zip(ng) {
                let (Some(n), Some(m)) = (n, m) else {
                    continue;
                };
                let Some(along) = curve.d1(t).1.unit() else {
                    continue;
                };
                let along = if against { -along } else { along };
                let a = n.cross(m).dot(along).atan2(n.dot(m));
                range = Some(range.map_or([a, a], |[lo, hi]| [lo.min(a), hi.max(a)]));
            }
            range
        });
        out.edges.push(points);
        out.edge_ids.push(e);
        out.edge_faces.push(
            used.iter()
                .filter_map(|(f, _)| index.get(f).copied())
                .collect(),
        );
        out.edge_turns.push(turn);
        out.edge_split.push(
            pair.is_some_and(|(f, g, _)| same_domain(&b.face(f).surface, &b.face(g).surface)),
        );
    }
    Ok(out)
}

/// The faces as one binary glTF mesh, `colors` (`#rrggbb`, one per face) giving `COLOR_0`.
pub fn glb(faces: &[Face], colors: Option<&[String]>) -> Vec<u8> {
    pack(faces, colors, None)
}

/// [`glb`] of the display's faces, with its edges as lines: one primitive of the edges between
/// faces and one of the seams and the edges a split made, told apart by `extras.lines` (`edges`
/// or `seams`). Each line node has its edge's index as `_EDGE`, a seam's being one past the last,
/// and the mesh's `extras.edges` gives each edge's `faces`, `turn` and `split`.
pub fn glb_with_edges(d: &Display, colors: Option<&[String]>) -> Vec<u8> {
    pack(&d.faces, colors, Some(d))
}

/// One kind of line: its nodes, the edge each belongs to, and its segments.
#[derive(Default)]
struct Lines {
    positions: Vec<[f32; 3]>,
    edge_of: Vec<f32>,
    segments: Vec<u32>,
}

impl Lines {
    fn add(&mut self, line: &[Point3], edge: usize) {
        if line.len() < 2 {
            return;
        }
        let base = self.positions.len() as u32;
        self.positions.extend(line.iter().map(|&p| f32s(p)));
        self.edge_of
            .extend(std::iter::repeat_n(edge as f32, line.len()));
        self.segments
            .extend((0..line.len() as u32 - 1).flat_map(|k| [base + k, base + k + 1]));
    }
}

fn pack(faces: &[Face], colors: Option<&[String]>, edges: Option<&Display>) -> Vec<u8> {
    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut nor: Vec<[f32; 3]> = Vec::new();
    let mut ids: Vec<f32> = Vec::new();
    let mut idx: Vec<u32> = Vec::new();
    let mut rgba: Vec<[u8; 4]> = Vec::new();
    for (k, f) in faces.iter().enumerate() {
        let base = pos.len() as u32;
        pos.extend(&f.positions);
        nor.extend(&f.normals);
        ids.extend(std::iter::repeat_n(k as f32, f.positions.len()));
        idx.extend(f.triangles.iter().flat_map(|t| t.map(|i| i + base)));
        if let Some(c) = colors.and_then(|c| c.get(k)) {
            let hex =
                |i: usize| u8::from_str_radix(c.get(i..i + 2).unwrap_or("b4"), 16).unwrap_or(180);
            rgba.extend(std::iter::repeat_n(
                [hex(1), hex(3), hex(5), 255],
                f.positions.len(),
            ));
        }
    }
    let mut bin: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut add = |bytes: Vec<u8>, kind: &str, count: usize, comp: u32, target: u32| {
        let offset = bin.len();
        bin.extend(&bytes);
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        views.push(format!(
            r#"{{"buffer":0,"byteOffset":{offset},"byteLength":{},"target":{target}}}"#,
            bytes.len()
        ));
        accessors.push((views.len() - 1, comp, count, kind.to_string()));
        accessors.len() - 1
    };
    let le3 = |v: &[[f32; 3]]| {
        v.iter()
            .flat_map(|p| p.iter().flat_map(|c| c.to_le_bytes()))
            .collect()
    };
    let a_pos = add(le3(&pos), "VEC3", pos.len(), 5126, 34962);
    let a_nor = add(le3(&nor), "VEC3", nor.len(), 5126, 34962);
    let a_face = add(
        ids.iter().flat_map(|c| c.to_le_bytes()).collect(),
        "SCALAR",
        ids.len(),
        5126,
        34962,
    );
    let a_idx = add(
        idx.iter().flat_map(|c| c.to_le_bytes()).collect(),
        "SCALAR",
        idx.len(),
        5125,
        34963,
    );
    let a_color = (!rgba.is_empty()).then(|| {
        add(
            rgba.iter().flatten().copied().collect(),
            "VEC4",
            rgba.len(),
            5121,
            34962,
        )
    });
    let (mut drawn, mut quiet) = (Lines::default(), Lines::default());
    if let Some(d) = edges {
        for (k, line) in d.edges.iter().enumerate() {
            let split = d.edge_split.get(k).copied().unwrap_or(false);
            if split { &mut quiet } else { &mut drawn }.add(line, k);
        }
        for seam in &d.seams {
            quiet.add(seam, d.edges.len());
        }
    }
    // Each kind's accessors: positions, edge indices and segments.
    let line_prims: Vec<(&str, [usize; 3], &Lines)> = [("edges", &drawn), ("seams", &quiet)]
        .into_iter()
        .filter(|(_, l)| !l.segments.is_empty())
        .map(|(kind, l)| {
            let p = add(le3(&l.positions), "VEC3", l.positions.len(), 5126, 34962);
            let e = add(
                l.edge_of.iter().flat_map(|c| c.to_le_bytes()).collect(),
                "SCALAR",
                l.edge_of.len(),
                5126,
                34962,
            );
            let i = add(
                l.segments.iter().flat_map(|c| c.to_le_bytes()).collect(),
                "SCALAR",
                l.segments.len(),
                5125,
                34963,
            );
            (kind, [p, e, i], l)
        })
        .collect();
    let bounds = |v: &[[f32; 3]]| {
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for p in v {
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
        (lo, hi)
    };
    let line_bounds: Vec<(usize, [f32; 3], [f32; 3])> = line_prims
        .iter()
        .map(|(_, [p, ..], l)| {
            let (lo, hi) = bounds(&l.positions);
            (*p, lo, hi)
        })
        .collect();
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for p in &pos {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    let num = |v: f32| {
        if v.is_finite() {
            format!("{v}")
        } else {
            "0".to_string()
        }
    };
    let acc_json: Vec<String> = accessors
        .iter()
        .enumerate()
        .map(|(i, (view, comp, count, kind))| {
            let mut s = format!(
                r#"{{"bufferView":{view},"componentType":{comp},"count":{count},"type":"{kind}""#
            );
            let range = if i == a_pos {
                Some((lo, hi))
            } else {
                line_bounds
                    .iter()
                    .find(|b| b.0 == i)
                    .map(|&(_, lo, hi)| (lo, hi))
            };
            if let Some((lo, hi)) = range {
                s += &format!(
                    r#","min":[{},{},{}],"max":[{},{},{}]"#,
                    num(lo[0]),
                    num(lo[1]),
                    num(lo[2]),
                    num(hi[0]),
                    num(hi[1]),
                    num(hi[2])
                );
            }
            if Some(i) == a_color {
                s += r#","normalized":true"#;
            }
            s + "}"
        })
        .collect();
    let mut attrs = format!(r#""POSITION":{a_pos},"NORMAL":{a_nor},"_FACE":{a_face}"#);
    if let Some(c) = a_color {
        attrs += &format!(r#","COLOR_0":{c}"#);
    }
    let mut prims = format!(r#"{{"attributes":{{{attrs}}},"indices":{a_idx}}}"#);
    for (kind, [p, e, i], _) in &line_prims {
        prims += &format!(
            concat!(
                r#",{{"attributes":{{"POSITION":{},"_EDGE":{}}},"indices":{},"mode":1,"#,
                r#""extras":{{"lines":"{}"}}}}"#
            ),
            p, e, i, kind
        );
    }
    let table = edges.map_or(String::new(), |d| {
        let rows: Vec<String> = (0..d.edges.len())
            .map(|k| {
                // A list shorter than `edges` says nothing of the edges past its end.
                let faces: Vec<String> = d
                    .edge_faces
                    .get(k)
                    .map_or(Vec::new(), |f| f.iter().map(usize::to_string).collect());
                let turn = match d.edge_turns.get(k).copied().flatten() {
                    Some([a, b]) if a.is_finite() && b.is_finite() => format!("[{a},{b}]"),
                    _ => "null".to_string(),
                };
                format!(
                    r#"{{"faces":[{}],"turn":{turn},"split":{}}}"#,
                    faces.join(","),
                    d.edge_split.get(k).copied().unwrap_or(false)
                )
            })
            .collect();
        format!(r#","extras":{{"edges":[{}]}}"#, rows.join(","))
    });
    let json = format!(
        concat!(
            r#"{{"asset":{{"version":"2.0","generator":"springrep"}},"scene":0,"#,
            r#""scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"#,
            r#""meshes":[{{"primitives":[{prims}]{table}}}],"#,
            r#""buffers":[{{"byteLength":{len}}}],"bufferViews":[{views}],"accessors":[{accs}]}}"#
        ),
        prims = prims,
        table = table,
        len = bin.len(),
        views = views.join(","),
        accs = acc_json.join(","),
    );
    let mut body = json.into_bytes();
    while !body.len().is_multiple_of(4) {
        body.push(b' ');
    }
    let total = 12 + 8 + body.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend(0x4654_6C67u32.to_le_bytes());
    out.extend(2u32.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend((body.len() as u32).to_le_bytes());
    out.extend(0x4E4F_534Au32.to_le_bytes());
    out.extend(&body);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(0x004E_4942u32.to_le_bytes());
    out.extend(&bin);
    out
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, TAU};

    use super::*;
    use crate::{
        geom::Surface,
        math::{Frame, Vec2, Vec3},
        profile::Profile,
        sweep::extrude,
    };

    #[test]
    fn a_cylinder_draws_three_faces_with_exact_normals_and_its_two_rims() {
        // A Ø20 × 10 cylinder: two caps and a side, the side's seam no edge, so the two circles
        // are drawn; every side node's normal points straight out from the axis.
        let b = extrude(
            &Profile::circle(Vec2::ZERO, 20.0),
            &Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap(),
            10.0,
            "can",
        )
        .unwrap();
        let d = display(&b).unwrap();
        assert_eq!(d.faces.len(), 3);
        assert_eq!(d.edges.len(), 2);
        assert!(d.edge_faces.iter().all(|f| f.len() == 2 && f[0] != f[1]));
        assert_eq!(d.seams.len(), 1);
        let ends = [d.seams[0][0], *d.seams[0].last().unwrap()];
        assert!((ends[0].z - ends[1].z).abs() == 10.0 && ends[0].x == ends[1].x);
        assert!(d.edge_split.iter().all(|s| !s));
        for t in &d.edge_turns {
            let [lo, hi] = t.expect("a rim joins two faces");
            assert!((lo - FRAC_PI_2).abs() < 1e-9 && (hi - FRAC_PI_2).abs() < 1e-9);
        }
        let side = d
            .faces
            .iter()
            .find(|f| f.normals.iter().all(|n| n[2].abs() < 1e-6))
            .expect("a side face");
        for (p, n) in side.positions.iter().zip(&side.normals) {
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!((n[0] - p[0] / r).abs() < 1e-5 && (n[1] - p[1] / r).abs() < 1e-5);
        }
        let bytes = glb(&d.faces, None);
        assert_eq!(&bytes[0..4], b"glTF");
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            bytes.len()
        );
    }

    #[test]
    fn a_cylinder_s_edge_ids_are_its_two_rims_and_not_its_seam() {
        let frame = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
        let b = crate::primitive::cylinder(&frame, 10.0, 10.0, "can").unwrap();
        let d = display(&b).unwrap();
        assert_eq!((d.edges.len(), d.edge_ids.len()), (2, 2));
        let mut heights: Vec<f64> = d
            .edges
            .iter()
            .zip(&d.edge_ids)
            .map(|(line, &e)| {
                let x = b.edge(e);
                let curve = x.curve.as_ref().unwrap();
                let ends = [x.range.0, x.range.1].map(|t| curve.eval(t));
                assert_eq!([line[0], *line.last().unwrap()], ends);
                assert_eq!(ends[0].z, ends[1].z, "edge {e:?} is no rim");
                ends[0].z
            })
            .collect();
        heights.sort_by(f64::total_cmp);
        assert_eq!(heights, [0.0, 10.0]);
        let seam = b
            .edge_ids()
            .find(
                |&e| matches!(b.edge_uses(e), &[c0, c1] if b.coedge_face(c0) == b.coedge_face(c1)),
            )
            .expect("the side's seam");
        assert!(!d.edge_ids.contains(&seam));
    }

    fn block(size: [f64; 3]) -> Brep {
        let frame = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
        crate::primitive::block(&frame, Vec3::new(size[0], size[1], size[2]), "block").unwrap()
    }

    /// How many edges turn by `angle` all along, within 1e-9.
    fn turning(d: &Display, angle: f64) -> usize {
        d.edge_turns
            .iter()
            .flatten()
            .filter(|t| t.iter().all(|a| (a - angle).abs() < 1e-9))
            .count()
    }

    #[test]
    fn a_block_s_twelve_edges_each_join_two_faces_at_a_convex_right_angle() {
        let d = display(&block([2.0, 3.0, 4.0])).unwrap();
        assert_eq!((d.edges.len(), d.seams.len()), (12, 0));
        assert_eq!(turning(&d, FRAC_PI_2), 12);
        assert!(d.edge_split.iter().all(|s| !s));
        // Each edge's points lie on both of the faces it names.
        for (line, faces) in d.edges.iter().zip(&d.edge_faces) {
            assert!(faces.len() == 2 && faces[0] != faces[1]);
            for &k in faces {
                let f = &d.faces[k];
                let (p, n) = (f.positions[0], f.normals[0]);
                for q in line {
                    let off = [q.x as f32 - p[0], q.y as f32 - p[1], q.z as f32 - p[2]];
                    assert!((0..3).map(|i| off[i] * n[i]).sum::<f32>().abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn a_block_s_edges_each_come_with_the_id_of_the_edge_they_draw() {
        let b = block([2.0, 3.0, 4.0]);
        let d = display(&b).unwrap();
        assert_eq!((d.edges.len(), d.edge_ids.len()), (12, 12));
        for ((line, &e), faces) in d.edges.iter().zip(&d.edge_ids).zip(&d.edge_faces) {
            let x = b.edge(e);
            let curve = x.curve.as_ref().unwrap();
            assert_eq!(
                [line[0], *line.last().unwrap()],
                [curve.eval(x.range.0), curve.eval(x.range.1)]
            );
            let mut drawn: Vec<FaceId> = faces.iter().map(|&k| d.ids[k]).collect();
            let mut using: Vec<FaceId> = b.edge_uses(e).iter().map(|&c| b.coedge_face(c)).collect();
            drawn.sort();
            using.sort();
            assert_eq!(drawn, using);
        }
    }

    #[test]
    fn a_notch_s_inner_edge_is_concave() {
        // A 4 × 4 × 4 block less a 2 × 2 corner through its height: an L whose one inner edge
        // has the solid on three sides of four.
        let frame = Frame::new(Vec3::new(2.0, 2.0, -1.0), Vec3::Z, Vec3::X).unwrap();
        let corner = crate::primitive::block(&frame, Vec3::new(3.0, 3.0, 6.0), "corner").unwrap();
        let l = crate::boolean::difference(&block([4.0; 3]), &corner).unwrap();
        let d = display(&l).unwrap();
        assert_eq!(d.edges.len(), 18);
        assert_eq!((turning(&d, FRAC_PI_2), turning(&d, -FRAC_PI_2)), (17, 1));
    }

    #[test]
    fn a_fillet_meets_the_faces_it_rounds_into_with_no_turn() {
        let b = block([4.0, 5.0, 6.0]);
        let edge = b
            .edge_ids()
            .find(|&e| {
                let x = b.edge(e);
                let c = x.curve.as_ref().unwrap();
                let (p, q) = (c.eval(x.range.0), c.eval(x.range.1));
                p.x == 0.0 && q.x == 0.0 && p.y == 0.0 && q.y == 0.0
            })
            .expect("the edge along z through the origin");
        let d = display(&crate::blend::fillet_edges(&b, &[edge], 1.0, "round").unwrap()).unwrap();
        // The round's two straight sides are smooth; its two arcs and the other eleven edges,
        // two of them cut short, are right angles.
        assert_eq!(d.edges.len(), 15);
        assert_eq!((turning(&d, 0.0), turning(&d, FRAC_PI_2)), (2, 13));
        assert!(d.edge_split.iter().all(|s| !s));
    }

    #[test]
    fn an_edge_between_two_faces_on_one_plane_is_flagged_as_a_split() {
        // A 4 × 3 × 2 prism whose outline has a fifth corner halfway along one side: that side is
        // two faces on one plane, and the upright edge between them is no change in the shape.
        let pts = [[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]];
        let outline = Profile::polygon(
            &pts.map(|p| Vec2::new(p[0], p[1])),
            &["a", "b", "c", "d", "e"],
        );
        let frame = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
        let d = display(&extrude(&outline, &frame, 2.0, "prism").unwrap()).unwrap();
        assert_eq!((d.edges.len(), d.seams.len()), (15, 0));
        let split: Vec<usize> = (0..15).filter(|&k| d.edge_split[k]).collect();
        assert_eq!(split.len(), 1);
        let k = split[0];
        assert!(d.edges[k].iter().all(|p| p.x == 2.0 && p.y == 0.0));
        assert_eq!(d.edge_turns[k], Some([0.0, 0.0]));
        assert!(d.edge_faces[k].len() == 2 && d.edge_faces[k][0] != d.edge_faces[k][1]);
        assert_eq!(turning(&d, FRAC_PI_2), 14);
    }

    /// The JSON chunk of a binary glTF.
    fn json_of(bytes: &[u8]) -> String {
        assert_eq!(&bytes[0..4], b"glTF");
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            bytes.len()
        );
        let n = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        String::from_utf8(bytes[20..20 + n].to_vec()).unwrap()
    }

    #[test]
    fn a_glb_with_edges_tables_each_edge_and_draws_seams_apart() {
        let b = extrude(
            &Profile::circle(Vec2::ZERO, 20.0),
            &Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap(),
            10.0,
            "can",
        )
        .unwrap();
        let d = display(&b).unwrap();
        assert!(!json_of(&glb(&d.faces, None)).contains(r#""mode":1"#));
        let json = json_of(&glb_with_edges(&d, None));
        assert_eq!(json.matches(r#""mode":1"#).count(), 2);
        assert_eq!(json.matches("_EDGE").count(), 2);
        assert!(json.contains(r#""extras":{"lines":"edges"}"#));
        assert!(json.contains(r#""extras":{"lines":"seams"}"#));
        // Both rims: two faces each, a right angle all round, no split.
        let turn = format!("[{FRAC_PI_2},{FRAC_PI_2}]");
        let row = |faces: &[usize]| {
            format!(
                r#"{{"faces":[{},{}],"turn":{turn},"split":false}}"#,
                faces[0], faces[1]
            )
        };
        let table = format!(
            r#""extras":{{"edges":[{},{}]}}"#,
            row(&d.edge_faces[0]),
            row(&d.edge_faces[1])
        );
        assert!(json.contains(&table), "{json}");
        // A display put together by hand, its lists short of its edges, is unknown past them.
        let mut bare = d.clone();
        bare.edge_faces.truncate(1);
        bare.edge_turns.clear();
        bare.edge_split.clear();
        let json = json_of(&glb_with_edges(&bare, None));
        assert!(
            json.contains(r#"{"faces":[],"turn":null,"split":false}]}"#),
            "{json}"
        );
    }

    #[test]
    fn each_triangle_at_a_cone_apex_has_its_own_node_with_the_normal_along_its_middle() {
        // A cone of radius 2 and height 4, its apex up: the apex has no one normal, so each
        // triangle there has its own apex node, whose normal is that of the ruling halfway round
        // the triangle, between its far corners.
        let frame = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
        let b = crate::primitive::cone(&frame, 2.0, 0.0, 4.0, "cone").unwrap();
        let d = display_within(&b, 0.01, 0.01).unwrap();
        let (cos, sin) = (4.0 / 20f32.sqrt(), 2.0 / 20f32.sqrt());
        let mut fans = 0;
        for f in &d.faces {
            let apex = |i: u32| {
                let p = f.positions[i as usize];
                (p[0].hypot(p[1]) + (p[2] - 4.0).abs()) < 1e-5
            };
            for t in &f.triangles {
                let Some(k) = (0..3).find(|&k| apex(t[k])) else {
                    continue;
                };
                fans += 1;
                let a = t[k];
                assert_eq!(
                    f.triangles.iter().filter(|s| s.contains(&a)).count(),
                    1,
                    "apex node {a} is shared"
                );
                let [p, q] = [t[(k + 1) % 3], t[(k + 2) % 3]].map(|j| f.positions[j as usize]);
                // Halfway round between the far corners: their directions from the axis, summed.
                let (rp, rq) = (p[0].hypot(p[1]), q[0].hypot(q[1]));
                let mid = (p[1] / rp + q[1] / rq).atan2(p[0] / rp + q[0] / rq);
                let want = [cos * mid.cos(), cos * mid.sin(), sin];
                let n = f.normals[a as usize];
                assert!(
                    (0..3).all(|j| (n[j] - want[j]).abs() < 1e-5),
                    "apex normal {n:?} against {want:?}"
                );
            }
        }
        assert!(fans >= 8, "{fans} triangles at the apex");
    }

    #[test]
    fn a_cone_apex_node_faces_out_wherever_the_cone_stands() {
        // As above, on cones standing on frames away from the origin, their apex up or down. The
        // apex's parameter there is rounded from the frame, and on most of these lands past the
        // apex: its normal must still face out of the cone, cos α along the triangle's middle
        // away from the axis and sin α along the axis away from the base, tan α = r / h.
        let mut fans = 0;
        for (k, z) in [
            Vec3::Z,
            Vec3::new(0.3, 0.1, 0.9),
            Vec3::new(0.866, 0.0, 0.5),
            Vec3::new(0.2, -0.7, 0.3),
        ]
        .into_iter()
        .enumerate()
        {
            for (j, (bottom, top, height)) in [(0.0, 1.7, 2.3), (2.0, 0.0, 5.0), (3.3, 0.0, 1.1)]
                .into_iter()
                .enumerate()
            {
                let at = Vec3::new(1.0, -2.0, 0.5) * (0.37 * (3 * k + j + 1) as f64);
                let frame = Frame::from_axis(at, z.unit().unwrap()).unwrap();
                let b = crate::primitive::cone(&frame, bottom, top, height, "cone").unwrap();
                let d = display_within(&b, 0.01, 0.01).unwrap();
                let (radius, up) = if top > bottom {
                    (top, -1.0)
                } else {
                    (bottom, 1.0)
                };
                let apex = frame.origin + frame.z * if top > bottom { 0.0 } else { height };
                let alpha = f64::atan2(radius, height);
                for f in &d.faces {
                    let local = |i: u32| {
                        let p = f.positions[i as usize];
                        let p = Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
                        frame.to_local(p - apex + frame.origin)
                    };
                    for t in &f.triangles {
                        let Some(i) = (0..3).find(|&i| local(t[i]).norm() < 1e-5) else {
                            continue;
                        };
                        fans += 1;
                        let (p, q) = (local(t[(i + 1) % 3]), local(t[(i + 2) % 3]));
                        // Halfway round between the far corners: their directions from the
                        // axis, summed.
                        let (rp, rq) = (p.x.hypot(p.y), q.x.hypot(q.y));
                        let mid = (p.y / rp + q.y / rq).atan2(p.x / rp + q.x / rq);
                        let want = frame.x * (alpha.cos() * mid.cos())
                            + frame.y * (alpha.cos() * mid.sin())
                            + frame.z * (up * alpha.sin());
                        let n = f.normals[t[i] as usize];
                        let n = Vec3::new(n[0] as f64, n[1] as f64, n[2] as f64);
                        assert!(
                            n.dist(want) < 1e-5,
                            "cone {k} {j}: apex normal {n:?} against {want:?}"
                        );
                    }
                }
            }
        }
        assert!(fans >= 8 * 12, "{fans} triangles at the apexes");
    }

    #[test]
    fn a_spindle_torus_draws_its_dimples_facing_out() {
        // A spindle torus of centre circle `R` and tube `r > R` meets its axis in a dimple at the
        // height ±h, h² = r² − R², where the tube's outer arc reaches the axis at the angle whose
        // cosine is −R/r. Each node there faces out of the solid along the axis by h/r: up at the
        // top dimple, down at the bottom one, on frames where the pole's radius rounds either way.
        let mut nodes = 0;
        for (k, (major, minor)) in [(2.0, 3.0), (1.1, 1.3), (0.3, 1.7)].into_iter().enumerate() {
            for j in 0..4 {
                let at = Vec3::new(1.0, -2.0, 0.5) * (0.73 * j as f64);
                let axis = Vec3::new(0.2 * j as f64, -0.1, 1.0).unit().unwrap();
                let frame = Frame::from_axis(at, axis).unwrap();
                let b = crate::primitive::spindle_torus(&frame, major, minor, "t").unwrap();
                let d = display_within(&b, 0.01, 0.01).unwrap();
                let h = (minor * minor - major * major).sqrt();
                for f in &d.faces {
                    for (p, n) in f.positions.iter().zip(&f.normals) {
                        let p = Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
                        let l = frame.to_local(p);
                        if l.x.hypot(l.y) > 1e-5 || (l.z.abs() - h).abs() > 1e-5 {
                            continue;
                        }
                        nodes += 1;
                        let n = Vec3::new(n[0] as f64, n[1] as f64, n[2] as f64);
                        let along = n.dot(frame.z);
                        let want = l.z.signum() * h / minor;
                        assert!(
                            (along - want).abs() < 1e-5,
                            "torus {k} {j}: {n:?} at {l:?} has {along} along the axis, not {want}"
                        );
                    }
                }
            }
        }
        assert!(nodes >= 12 * 16, "{nodes} nodes at the dimples");
    }

    #[test]
    fn a_turned_spline_draws_its_tip_facing_out() {
        // A spline from (2, 0) to the axis at (0, 3.2), turned about the axis on frames away from
        // the origin: the tip is a pole of the surface of revolution, which the spline leaves along
        // its end tangent (−a, b), a, b > 0. Each node there faces out along the axis by a / |t|,
        // the end tangent's turn from the axis, however the meridian's end rounds about the axis.
        use crate::{
            geom::BSpline,
            profile::{NamedSegment, ProfileLoop, Segment},
            sweep::revolve,
        };
        let mut nodes = 0;
        for j in 0..6 {
            let pts = [
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(1.8, 1.5, 0.0),
                Vec3::new(1.0, 2.6 + 0.01 * j as f64, 0.0),
                Vec3::new(0.0, 3.2, 0.0),
            ];
            let side = BSpline::interpolate(&pts).unwrap();
            let (_, hi) = side.domain();
            let t = side.eval_ders(hi, 1)[1];
            let want = t.x.abs() / t.x.hypot(t.y);
            let line =
                |a: Vec2, b: Vec2, name: &str| NamedSegment::new(Segment::Line { a, b }, name);
            let profile = Profile {
                loops: vec![ProfileLoop {
                    segments: vec![
                        line(Vec2::ZERO, Vec2::new(2.0, 0.0), "base"),
                        NamedSegment::new(
                            Segment::Spline {
                                curve: side,
                                reversed: false,
                            },
                            "side",
                        ),
                        line(Vec2::new(0.0, 3.2), Vec2::ZERO, "axis"),
                    ],
                }],
            };
            let at = Vec3::new(1.0, -2.0, 0.5) * (0.61 * j as f64);
            let axis = Vec3::new(0.1 * j as f64, 0.2, 1.0).unit().unwrap();
            let frame = Frame::from_axis(at, axis).unwrap();
            let sketch = Frame::new(at, -frame.y, frame.x).unwrap();
            let b = revolve(&profile, &sketch, at, axis, std::f64::consts::TAU, "r").unwrap();
            let d = display_within(&b, 0.01, 0.01).unwrap();
            for f in &d.faces {
                for (p, n) in f.positions.iter().zip(&f.normals) {
                    let p = Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
                    let l = frame.to_local(p);
                    if l.x.hypot(l.y) > 1e-5 || (l.z - 3.2).abs() > 1e-5 {
                        continue;
                    }
                    nodes += 1;
                    let n = Vec3::new(n[0] as f64, n[1] as f64, n[2] as f64);
                    let along = n.dot(frame.z);
                    assert!(
                        (along - want).abs() < 1e-5,
                        "tip {j}: {n:?} has {along} along the axis, not {want}"
                    );
                }
            }
        }
        assert!(nodes >= 6 * 8, "{nodes} nodes at the tips");
    }

    #[test]
    fn a_ball_keeps_one_normal_at_each_pole() {
        let frame = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
        let b = crate::primitive::sphere(&frame, 3.0, "ball").unwrap();
        let d = display_within(&b, 0.01, 0.01).unwrap();
        assert!(d.edge_ids.is_empty());
        for f in &d.faces {
            for (p, n) in f.positions.iter().zip(&f.normals) {
                let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                assert!(
                    (0..3).all(|j| (n[j] - p[j] / r).abs() < 1e-5),
                    "{p:?} has {n:?}"
                );
            }
        }
    }

    #[test]
    fn an_edge_deflection_that_is_not_positive_and_finite_is_refused() {
        let frame = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
        let b = crate::primitive::cylinder(&frame, 50.0, 50.0, "can").unwrap();
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            for r in [
                display_within(&b, DEFLECTION_MM, bad),
                display_with(
                    &b,
                    &DisplayOptions::default().edges(MeshOptions::new(bad, ANGLE)),
                ),
                display_with(
                    &b,
                    &DisplayOptions::default().edges(MeshOptions::new(EDGE_DEFLECTION_MM, bad)),
                ),
            ] {
                assert!(
                    matches!(&r, Err(crate::Error::InvalidInput(m)) if m.contains("edge deflection")),
                    "{bad} gave points per edge {:?}",
                    r.map(|d| d.edges.iter().map(Vec::len).collect::<Vec<_>>())
                );
            }
        }
    }

    #[test]
    fn a_cylinder_s_rims_and_side_are_as_fine_as_the_display_options_ask() {
        let radius = 50.0;
        let b = crate::primitive::cylinder(&Frame::WORLD, radius, 50.0, "can").unwrap();
        let default = DisplayOptions::default();
        assert_eq!(
            glb_with_edges(&display_with(&b, &default).unwrap(), None),
            glb_with_edges(&display(&b).unwrap(), None),
        );
        let within = default
            .faces(MeshOptions::new(1.0, ANGLE))
            .edges(MeshOptions::new(0.05, ANGLE));
        assert_eq!(
            glb_with_edges(&display_within(&b, 1.0, 0.05).unwrap(), None),
            glb_with_edges(&display_with(&b, &within).unwrap(), None),
        );
        // A circle is cut into equal arcs, each turning by no more than the angular deflection
        // nor than the arc whose chord sags by the linear one.
        let arcs = |o: MeshOptions| {
            let sagging = 2.0 * (1.0 - o.linear / radius).acos();
            (TAU / o.angular.min(sagging)).ceil() as usize
        };
        let fine = MeshOptions::new(1.0, 0.1);
        let coarse = MeshOptions::new(1.0, 0.5);
        for (faces, edges, options) in [
            (
                MeshOptions::new(DEFLECTION_MM, ANGLE),
                MeshOptions::new(EDGE_DEFLECTION_MM, ANGLE),
                default,
            ),
            (fine, coarse, default.faces(fine).edges(coarse)),
            (coarse, fine, default.edges(fine).faces(coarse)),
        ] {
            assert_eq!((options.faces, options.edges), (faces, edges));
            let d = display_with(&b, &options).unwrap();
            let rim_segments: Vec<usize> = d.edges.iter().map(|e| e.len() - 1).collect();
            assert_eq!(rim_segments, [arcs(edges); 2], "{options:?}");
            let side = d
                .ids
                .iter()
                .position(|&f| matches!(b.face(f).surface, Surface::Cylinder(_)))
                .expect("a side face");
            assert_eq!(
                d.faces[side].triangles.len(),
                2 * arcs(faces),
                "{options:?}"
            );
        }
    }

    /// A tube swept up a line, twisted eight turns over it, its side winding round its patch: each
    /// node's normal is the surface's where the node lies, from the parameters its triangle was
    /// meshed at, on the caps too, whose loops run against the side's. A sample of the nodes is
    /// held to the normal at the point found on the surface again. The display keeps its points in
    /// single precision, some 6e-7 off at this size, and on the thread's crest the normal turns
    /// about 1e4 per mm across it: a node's normal is held to 1e-2, where a wrong parameter, sheet
    /// or side would be off by about one.
    #[test]
    fn a_tube_twisted_eight_turns_draws_each_node_with_its_surface_s_normal() {
        use crate::geom::{BSpline, Curve};
        let ctrl = (0..4).map(|k| Vec3::Z * (10.0 * k as f64 / 3.0)).collect();
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let path = Curve::BSpline(BSpline::new(3, knots, ctrl).unwrap());
        let disk = Profile::circle(Vec2::new(1.5, 0.0), 1.0);
        let tube =
            crate::sweep::along_curve(&disk, &Frame::WORLD, &path, (0.0, 1.0), 8.0 * TAU, "t")
                .unwrap();
        let d = display_within(&tube, 1.19e-2, 1.19e-2).unwrap();
        assert_eq!(d.faces.len(), 3);
        let v = |p: [f32; 3]| Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
        for (face, &f) in d.faces.iter().zip(&d.ids) {
            assert!(!face.triangles.is_empty());
            let x = tube.face(f);
            for (p, n) in face.positions.iter().zip(&face.normals).step_by(97) {
                let p = v(*p);
                let uv = x.surface.project(p);
                assert!(x.surface.eval(uv.x, uv.y).dist(p) < 1e-5, "{p:?}");
                let m = x.surface.normal(uv.x, uv.y);
                let m = if x.reversed { -m } else { m };
                assert!(v(*n).dist(m) < 1e-2, "{n:?} against {m:?} at {p:?}");
            }
        }
    }
}
