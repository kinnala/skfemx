//! Gmsh `.msh` files: MSH 2.2 and 4.1, ASCII and binary.

use super::{encode_tags, facet_vertices, file_cell, file_points, fmt_f64, quadratic_order, Block, BlockTags, Cursor, Field, Kind, Raw};
use crate::mesh::Mesh;
use crate::refcell::CellType;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

/// (kind, number of nodes, higher order) of a Gmsh element type.
fn element_type(t: i64) -> Option<(Kind, usize, bool)> {
    use Kind::*;
    Some(match t {
        1 => (Line, 2, false),
        2 => (Tri, 3, false),
        3 => (Quad, 4, false),
        4 => (Tet, 4, false),
        5 => (Hex, 8, false),
        6 => (Other(3), 6, false),   // prism
        7 => (Other(3), 5, false),   // pyramid
        8 => (Line, 3, true),
        9 => (Tri, 6, true),
        10 => (Quad, 9, true),
        11 => (Tet, 10, true),
        12 => (Hex, 27, true),
        13 => (Other(3), 18, true),
        14 => (Other(3), 14, true),
        15 => (Vertex, 1, false),
        16 => (Quad, 8, true),
        17 => (Hex, 20, true),
        18 => (Other(3), 15, true),
        19 => (Other(3), 13, true),
        20 => (Tri, 9, true),
        21 => (Tri, 10, true),
        22 => (Tri, 12, true),
        23 => (Tri, 15, true),
        24 => (Tri, 15, true),
        25 => (Tri, 21, true),
        26 => (Line, 4, true),
        27 => (Line, 5, true),
        28 => (Line, 6, true),
        29 => (Tet, 20, true),
        30 => (Tet, 35, true),
        31 => (Tet, 56, true),
        36 => (Quad, 16, true),
        37 => (Quad, 25, true),
        92 => (Hex, 64, true),
        93 => (Hex, 125, true),
        _ => return None,
    })
}

fn gmsh_type(k: Kind) -> i64 {
    match k {
        Kind::Line => 1,
        Kind::Tri => 2,
        Kind::Quad => 3,
        Kind::Tet => 4,
        Kind::Hex => 5,
        _ => 15,
    }
}

struct Entity {
    phys: Vec<i64>,
}

/// Node tags of the file to point indices.
struct NodeMap {
    dense: Vec<usize>,
    sparse: HashMap<usize, usize>,
}

impl NodeMap {
    fn new() -> Self {
        NodeMap { dense: vec![], sparse: HashMap::new() }
    }
    fn insert(&mut self, tag: usize, i: usize) {
        if tag < 4 * (i + 1) + 1024 {
            if self.dense.len() <= tag {
                self.dense.resize(tag + 1, usize::MAX);
            }
            self.dense[tag] = i;
        } else {
            self.sparse.insert(tag, i);
        }
    }
    fn get(&self, tag: usize) -> Result<usize, String> {
        match self.dense.get(tag) {
            Some(&i) if i != usize::MAX => Ok(i),
            _ => self.sparse.get(&tag).copied().ok_or_else(|| format!("element refers to unknown node {tag}")),
        }
    }
}

/// Read a `.msh` file. With `data == false`, `$NodeData` and the
/// `$ElementData` that do not carry tags are skipped without being parsed.
pub fn read(bytes: &[u8], data: bool) -> Result<Raw, String> {
    let mut c = Cursor::new(bytes);
    let mut raw = Raw::default();
    let mut version = 0.0;
    let mut entities: [HashMap<i64, Entity>; 4] = Default::default();
    let mut nodes = NodeMap::new();
    let mut seen_format = false;
    loop {
        c.skip_ws();
        if c.eof() {
            break;
        }
        let head = c.line()?.trim().to_string();
        if !head.starts_with('$') {
            if !seen_format {
                return Err("not a Gmsh file: missing $MeshFormat".into());
            }
            continue;
        }
        let name = head[1..].to_string();
        match name.as_str() {
            "MeshFormat" => {
                let l = c.next_line()?;
                let mut it = l.split_whitespace();
                let v = it.next().unwrap_or("");
                version = v.parse::<f64>().map_err(|_| format!("bad $MeshFormat line '{l}'"))?;
                let ft: i64 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                let ds: usize = it.next().and_then(|s| s.parse().ok()).unwrap_or(8);
                if !(2.0..3.0).contains(&version) && !(4.1..4.2).contains(&version) {
                    return Err(format!(
                        "MSH format {v} is not supported: skfemx reads MSH 2.2 and 4.1 (re-save the mesh in Gmsh, \
                         e.g. with Mesh.MshFileVersion = 4.1)"
                    ));
                }
                if ft == 1 {
                    c.binary = true;
                    if ds != 4 && ds != 8 {
                        return Err(format!("unsupported data size {ds} in $MeshFormat"));
                    }
                    c.dsize = ds;
                    let one = c.bytes(4)?;
                    c.big_endian = if one == [1, 0, 0, 0] {
                        false
                    } else if one == [0, 0, 0, 1] {
                        true
                    } else {
                        return Err("bad endianness check in binary $MeshFormat".into());
                    };
                }
                seen_format = true;
                end(&mut c, &name)?;
            }
            _ if !seen_format => return Err("not a Gmsh file: missing $MeshFormat".into()),
            "PhysicalNames" => {
                let n: usize = c.next_line()?.parse().map_err(|_| "bad $PhysicalNames")?;
                for _ in 0..n {
                    let l = c.next_line()?;
                    let mut it = l.splitn(3, char::is_whitespace);
                    let d: usize = it.next().and_then(|s| s.parse().ok()).ok_or("bad $PhysicalNames entry")?;
                    let t: i64 = it.next().and_then(|s| s.trim().parse().ok()).ok_or("bad $PhysicalNames entry")?;
                    let nm = it.next().unwrap_or("").trim().trim_matches('"').to_string();
                    raw.names.insert((d, t), nm);
                }
                end(&mut c, &name)?;
            }
            "Entities" if version >= 4.0 => {
                read_entities(&mut c, &mut entities)?;
                end(&mut c, &name)?;
            }
            "Nodes" => {
                if version >= 4.0 {
                    read_nodes4(&mut c, &mut raw, &mut nodes)?;
                } else {
                    read_nodes2(&mut c, &mut raw, &mut nodes)?;
                }
                end(&mut c, &name)?;
            }
            "Elements" => {
                if version >= 4.0 {
                    read_elements4(&mut c, &mut raw, &nodes, &entities)?;
                } else {
                    read_elements2(&mut c, &mut raw, &nodes)?;
                }
                end(&mut c, &name)?;
            }
            "NodeData" | "ElementData" => {
                read_data(&mut c, &mut raw, &nodes, name == "NodeData", data)?;
                end(&mut c, &name)?;
            }
            _ => c.skip_past(format!("$End{name}").as_bytes())?,
        }
    }
    if !seen_format {
        return Err("not a Gmsh file: missing $MeshFormat".into());
    }
    if raw.points.is_empty() {
        return Err("the file has no $Nodes".into());
    }
    Ok(raw)
}

fn end(c: &mut Cursor, name: &str) -> Result<(), String> {
    let l = c.next_line()?;
    if l != format!("$End{name}") {
        return Err(format!("expected $End{name}, found '{}'", l.chars().take(40).collect::<String>()));
    }
    Ok(())
}

fn read_entities(c: &mut Cursor, ents: &mut [HashMap<i64, Entity>; 4]) -> Result<(), String> {
    let counts = [c.size()?, c.size()?, c.size()?, c.size()?];
    for (d, &n) in counts.iter().enumerate() {
        for _ in 0..n {
            let tag = c.int()?;
            let nb = if d == 0 { 3 } else { 6 };
            for _ in 0..nb {
                c.dbl()?;
            }
            let np = c.size()? as usize;
            let phys = (0..np).map(|_| c.int()).collect::<Result<Vec<_>, _>>()?;
            if d > 0 {
                let nbnd = c.size()? as usize;
                for _ in 0..nbnd {
                    c.int()?;
                }
            }
            ents[d].insert(tag, Entity { phys });
        }
    }
    Ok(())
}

fn read_nodes2(c: &mut Cursor, raw: &mut Raw, nodes: &mut NodeMap) -> Result<(), String> {
    let n: usize = c.next_line()?.parse().map_err(|_| "bad $Nodes count")?;
    raw.points.reserve(n);
    for _ in 0..n {
        let id = c.int()?;
        let x = [c.dbl()?, c.dbl()?, c.dbl()?];
        nodes.insert(id as usize, raw.points.len());
        raw.points.push(x);
    }
    Ok(())
}

fn read_nodes4(c: &mut Cursor, raw: &mut Raw, nodes: &mut NodeMap) -> Result<(), String> {
    let nblocks = c.size()? as usize;
    let n = c.size()? as usize;
    c.size()?;
    c.size()?;
    raw.points.reserve(n);
    for _ in 0..nblocks {
        let edim = c.int()?;
        c.int()?;
        let param = c.int()?;
        let m = c.size()? as usize;
        let tags = (0..m).map(|_| c.size()).collect::<Result<Vec<_>, _>>()?;
        let extra = if param != 0 { edim.max(0) as usize } else { 0 };
        for &t in &tags {
            let x = [c.dbl()?, c.dbl()?, c.dbl()?];
            for _ in 0..extra {
                c.dbl()?;
            }
            nodes.insert(t as usize, raw.points.len());
            raw.points.push(x);
        }
    }
    Ok(())
}

/// Append one element to the last block if it matches, else start a block.
#[allow(clippy::too_many_arguments)]
fn push_element(raw: &mut Raw, seen: &mut HashMap<usize, (usize, usize)>, kind: Kind, ho: bool, id: usize, corners: &[usize], all: &[usize], tag: Option<i64>) {
    if let Some(&(bi, e)) = seen.get(&id) {
        // the same element again, in another physical group
        if let Some(t) = tag {
            raw.blocks[bi].extra.push((e, t));
        }
        return;
    }
    let new = match raw.blocks.last() {
        Some(b) => b.kind != kind || matches!(b.tags, BlockTags::PerBlock(_)),
        None => true,
    };
    if new {
        raw.blocks.push(Block {
            kind,
            n: 0,
            conn: vec![],
            tags: BlockTags::PerElement(vec![]),
            ids: vec![],
            high_order: false,
            extra: vec![],
            nodes: vec![],
        });
    }
    let b = raw.blocks.last_mut().unwrap();
    b.n += 1;
    b.conn.extend_from_slice(corners);
    if let Some(o) = quadratic_order(kind, all.len(), true) {
        b.nodes.extend(o.iter().map(|&i| all[i]));
    }
    b.ids.push(id);
    b.high_order |= ho;
    if let BlockTags::PerElement(v) = &mut b.tags {
        v.push(tag.unwrap_or(0));
    }
    seen.insert(id, (raw.blocks.len() - 1, raw.blocks.last().unwrap().n - 1));
}

fn read_elements2(c: &mut Cursor, raw: &mut Raw, nodes: &NodeMap) -> Result<(), String> {
    let n: usize = c.next_line()?.parse().map_err(|_| "bad $Elements count")?;
    let mut corners = Vec::with_capacity(8);
    let mut all = Vec::with_capacity(27);
    let mut seen: HashMap<usize, (usize, usize)> = HashMap::new();
    if !c.binary {
        for _ in 0..n {
            let l = c.next_line()?;
            let v: Vec<i64> =
                l.split_whitespace().map(|s| s.parse::<i64>()).collect::<Result<_, _>>().map_err(|_| format!("bad element line '{l}'"))?;
            if v.len() < 3 {
                return Err(format!("bad element line '{l}'"));
            }
            let (id, ty, ntags) = (v[0], v[1], v[2] as usize);
            let Some((kind, nn, ho)) = element_type(ty) else {
                continue; // a self-contained line: unknown types can be skipped
            };
            if v.len() < 3 + ntags + nn {
                return Err(format!("bad element line '{l}'"));
            }
            let tag = if ntags > 0 { Some(v[3]) } else { None };
            corners.clear();
            all.clear();
            if kind.ncorners() == 0 {
                continue;
            }
            for &x in &v[3 + ntags..3 + ntags + nn] {
                all.push(nodes.get(x as usize)?);
            }
            corners.extend_from_slice(&all[..kind.ncorners()]);
            push_element(raw, &mut seen, kind, ho, id as usize, &corners, &all, tag);
        }
    } else {
        let mut done = 0;
        while done < n {
            let ty = c.bin_i32()? as i64;
            let nf = c.bin_i32()? as usize;
            let ntags = c.bin_i32()? as usize;
            let (kind, nn, ho) = element_type(ty).ok_or_else(|| format!("unsupported Gmsh element type {ty}"))?;
            for _ in 0..nf {
                let id = c.bin_i32()?;
                let mut tag = None;
                for k in 0..ntags {
                    let t = c.bin_i32()?;
                    if k == 0 {
                        tag = Some(t as i64);
                    }
                }
                corners.clear();
                all.clear();
                for _ in 0..nn {
                    let x = c.bin_i32()?;
                    all.push(nodes.get(x as usize)?);
                }
                if kind.ncorners() > 0 {
                    corners.extend_from_slice(&all[..kind.ncorners()]);
                    push_element(raw, &mut seen, kind, ho, id as usize, &corners, &all, tag);
                }
            }
            done += nf;
        }
    }
    Ok(())
}

fn read_elements4(c: &mut Cursor, raw: &mut Raw, nodes: &NodeMap, ents: &[HashMap<i64, Entity>; 4]) -> Result<(), String> {
    let nblocks = c.size()? as usize;
    c.size()?;
    c.size()?;
    c.size()?;
    for _ in 0..nblocks {
        let edim = c.int()?;
        let etag = c.int()?;
        let ty = c.int()?;
        let m = c.size()? as usize;
        let (kind, nn, ho) = element_type(ty).ok_or_else(|| format!("unsupported Gmsh element type {ty}"))?;
        let phys = ents
            .get(edim.clamp(0, 3) as usize)
            .and_then(|e| e.get(&etag))
            .map(|e| e.phys.clone())
            .unwrap_or_default();
        let nc = kind.ncorners();
        let mut b = Block {
            kind,
            n: m,
            conn: Vec::with_capacity(m * nc),
            tags: if phys.is_empty() { BlockTags::None } else { BlockTags::PerBlock(phys) },
            ids: Vec::with_capacity(m),
            high_order: ho,
            extra: vec![],
            nodes: vec![],
        };
        let order = quadratic_order(kind, nn, true);
        let mut all = Vec::with_capacity(nn);
        for _ in 0..m {
            b.ids.push(c.size()? as usize);
            all.clear();
            for _ in 0..nn {
                all.push(nodes.get(c.size()? as usize)?);
            }
            if nc > 0 {
                b.conn.extend_from_slice(&all[..nc]);
            }
            if let Some(o) = &order {
                b.nodes.extend(o.iter().map(|&i| all[i]));
            }
        }
        if nc > 0 {
            raw.blocks.push(b);
        }
    }
    Ok(())
}

fn read_data(c: &mut Cursor, raw: &mut Raw, nodes: &NodeMap, nodal: bool, keep: bool) -> Result<(), String> {
    let ns: usize = c.next_line()?.parse().map_err(|_| "bad data header")?;
    let mut name = String::from("data");
    for i in 0..ns {
        let s = c.next_line()?.trim_matches('"').to_string();
        if i == 0 {
            name = s;
        }
    }
    let nr: usize = c.next_line()?.parse().map_err(|_| "bad data header")?;
    for _ in 0..nr {
        c.next_line()?;
    }
    let ni: usize = c.next_line()?.parse().map_err(|_| "bad data header")?;
    let mut ints = vec![];
    for _ in 0..ni {
        ints.push(c.next_line()?.split_whitespace().next().unwrap_or("0").parse::<i64>().unwrap_or(0));
    }
    let ncomp = *ints.get(1).unwrap_or(&1) as usize;
    let n = *ints.get(2).unwrap_or(&0) as usize;
    if !keep && (nodal || !super::is_tag_field(&name)) {
        // skip the values: whole lines in ASCII files, fixed-size records in binary ones
        if c.binary {
            for _ in 0..n {
                c.int()?;
                for _ in 0..ncomp {
                    c.dbl()?;
                }
            }
            c.skip_ws();
        } else {
            for _ in 0..n {
                c.next_line()?;
            }
        }
        return Ok(());
    }
    let mut ids = Vec::with_capacity(n);
    let mut data = Vec::with_capacity(n * ncomp);
    for _ in 0..n {
        ids.push(c.int()? as usize);
        for _ in 0..ncomp {
            data.push(c.dbl()?);
        }
    }
    if c.binary {
        c.skip_ws();
    }
    let field = Field { name, ncomp, data, int: false };
    if nodal {
        let mut out = vec![f64::NAN; raw.points.len() * ncomp];
        for (r, &id) in ids.iter().enumerate() {
            let i = nodes.get(id)?;
            out[i * ncomp..(i + 1) * ncomp].copy_from_slice(&field.data[r * ncomp..(r + 1) * ncomp]);
        }
        raw.point_data.push(Field { data: out, ..field });
    } else {
        raw.elem_data.push((field, ids));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// writer

struct Out {
    buf: Vec<u8>,
    binary: bool,
    dsize: usize,
}

impl Out {
    fn text(&mut self, s: &str) {
        self.buf.extend_from_slice(s.as_bytes());
    }
    fn int(&mut self, x: i64) {
        if self.binary {
            self.buf.extend_from_slice(&(x as i32).to_le_bytes());
        } else {
            let _ = write!(self, "{x}");
        }
    }
    fn size(&mut self, x: u64) {
        if self.binary {
            if self.dsize == 4 {
                self.buf.extend_from_slice(&(x as u32).to_le_bytes());
            } else {
                self.buf.extend_from_slice(&x.to_le_bytes());
            }
        } else {
            let _ = write!(self, "{x}");
        }
    }
    fn dbl(&mut self, x: f64) {
        if self.binary {
            self.buf.extend_from_slice(&x.to_le_bytes());
        } else {
            self.text(&fmt_f64(x));
        }
    }
    /// separator in ASCII mode
    fn sp(&mut self) {
        if !self.binary {
            self.buf.push(b' ');
        }
    }
    fn nl(&mut self) {
        if !self.binary {
            self.buf.push(b'\n');
        }
    }
}

impl std::fmt::Write for Out {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.buf.extend_from_slice(s.as_bytes());
        Ok(())
    }
}

/// Elements of one physical "entity": all have the same set of tags.
struct Group {
    dim: usize,
    tag: i64,
    phys: Vec<i64>,
    /// vertex lists (file order)
    cells: Vec<Vec<usize>>,
    /// main cell index, for element data
    elems: Vec<usize>,
}

fn groups(mesh: &Mesh) -> (Vec<Group>, Vec<(usize, i64, String)>) {
    let dim = mesh.tdim();
    let mut names = vec![];
    let mut tag = 0i64;
    let mut sub_tag: BTreeMap<&str, i64> = BTreeMap::new();
    for k in mesh.tags.subdomains.keys() {
        tag += 1;
        sub_tag.insert(k, tag);
        names.push((dim, tag, k.clone()));
    }
    let mut bnd_tag: BTreeMap<&str, i64> = BTreeMap::new();
    for k in mesh.tags.boundaries.keys() {
        tag += 1;
        bnd_tag.insert(k, tag);
        names.push((dim - 1, tag, k.clone()));
    }
    // cells grouped by their set of subdomains
    let ne = mesh.nelems();
    let mut sig: Vec<Vec<i64>> = vec![vec![]; ne];
    for (k, v) in &mesh.tags.subdomains {
        for &e in v {
            sig[e].push(sub_tag[k.as_str()]);
        }
    }
    // runs of consecutive cells with the same subdomains (keeps the order)
    let mut out: Vec<Group> = vec![];
    let mut by_sig: HashMap<Vec<i64>, i64> = HashMap::new();
    let mut entity = 0;
    for e in 0..ne {
        let tag = *by_sig.entry(sig[e].clone()).or_insert_with(|| {
            entity += 1;
            entity
        });
        if out.last().map_or(true, |g| g.tag != tag) {
            out.push(Group { dim, tag, phys: sig[e].clone(), cells: vec![], elems: vec![] });
        }
        let g = out.last_mut().unwrap();
        g.cells.push(file_cell(mesh, e, true));
        g.elems.push(e);
    }
    // tagged facets grouped likewise
    let mut fsig: BTreeMap<usize, (Vec<i64>, usize)> = BTreeMap::new();
    for (k, v) in &mesh.tags.boundaries {
        let ori = mesh.tags.orientations.get(k);
        for (i, &f) in v.iter().enumerate() {
            let s = fsig.entry(f).or_insert((vec![], ori.map_or(0, |o| o[i] as usize)));
            s.0.push(bnd_tag[k.as_str()]);
        }
    }
    let mut by_fsig: HashMap<Vec<i64>, usize> = HashMap::new();
    let mut fentity = 0;
    for (f, (s, side)) in fsig {
        let g = *by_fsig.entry(s.clone()).or_insert_with(|| {
            fentity += 1;
            out.push(Group { dim: dim - 1, tag: fentity, phys: s.clone(), cells: vec![], elems: vec![] });
            out.len() - 1
        });
        out[g].cells.push(facet_vertices(mesh, f, side));
    }
    // paths of 3D meshes: physical curves of line cells, in the direction of
    // oriented paths (read back unoriented)
    if !mesh.tags.paths.is_empty() {
        let edges = &mesh.topo().edges;
        let mut path_tag: BTreeMap<&str, i64> = BTreeMap::new();
        for k in mesh.tags.paths.keys() {
            tag += 1;
            path_tag.insert(k, tag);
            names.push((1, tag, k.clone()));
        }
        let mut esig: BTreeMap<usize, (Vec<i64>, bool)> = BTreeMap::new();
        for (k, v) in &mesh.tags.paths {
            let ori = mesh.tags.path_orientations.get(k);
            for (i, &e) in v.iter().enumerate() {
                let s = esig.entry(e).or_insert((vec![], ori.is_some_and(|o| o[i] == 1)));
                s.0.push(path_tag[k.as_str()]);
            }
        }
        let mut by_esig: HashMap<Vec<i64>, usize> = HashMap::new();
        let mut eentity = 0;
        for (e, (s, rev)) in esig {
            let g = *by_esig.entry(s.clone()).or_insert_with(|| {
                eentity += 1;
                out.push(Group { dim: 1, tag: eentity, phys: s.clone(), cells: vec![], elems: vec![] });
                out.len() - 1
            });
            let [a, b] = edges[e];
            out[g].cells.push(if rev { vec![b, a] } else { vec![a, b] });
        }
    }
    (out, names)
}

/// The kind of the cells of a group of dimension `d`.
fn group_kind(mesh: &Mesh, d: usize) -> Kind {
    if d == mesh.tdim() {
        Kind::of_cell(mesh.cell)
    } else if d + 1 == mesh.tdim() {
        facet_kind(mesh.cell)
    } else {
        Kind::Line
    }
}

fn facet_kind(c: CellType) -> Kind {
    match c {
        CellType::Line => Kind::Vertex,
        CellType::Tri | CellType::Quad => Kind::Line,
        CellType::Tet => Kind::Tri,
        CellType::Hex => Kind::Quad,
    }
}

/// Write MSH 4.1 (`version41`) or 2.2, ASCII or binary.
pub fn write(mesh: &Mesh, point_data: &[Field], cell_data: &[Field], version41: bool, binary: bool) -> Result<Vec<u8>, String> {
    let dim = mesh.tdim();
    let pts = file_points(mesh);
    // points: the vertices, or all nodes of quadratic meshes
    let nv = pts.len();
    let ne = mesh.nelems();
    let (groups, names) = groups(mesh);
    let mut o = Out { buf: Vec::with_capacity(64 * (nv + ne)), binary: false, dsize: 8 };
    let vs = if version41 { "4.1" } else { "2.2" };
    o.text(&format!("$MeshFormat\n{vs} {} 8\n", binary as i32));
    if binary {
        o.buf.extend_from_slice(&1i32.to_le_bytes());
        o.text("\n");
    }
    o.text("$EndMeshFormat\n");
    if !names.is_empty() {
        o.text(&format!("$PhysicalNames\n{}\n", names.len()));
        for (d, t, n) in &names {
            o.text(&format!("{d} {t} \"{}\"\n", n.replace('"', "'")));
        }
        o.text("$EndPhysicalNames\n");
    }
    let main_kind = Kind::of_cell(mesh.cell);
    let x = |v: usize, d: usize| pts[v][d];
    // quadratic cells: triangle6, quad9, tetra10, hexahedron27
    let main_type = match (mesh.quadratic.is_some(), main_kind) {
        (true, Kind::Tri) => 9,
        (true, Kind::Quad) => 10,
        (true, Kind::Tet) => 11,
        (true, Kind::Hex) => 12,
        _ => gmsh_type(main_kind),
    };
    let type_of = |k: Kind| if k == main_kind { main_type } else { gmsh_type(k) };
    o.binary = binary;
    if version41 {
        // entities: no points or bounding entities, a box per entity
        let (lo, hi) = bbox(mesh);
        o.text("$Entities\n");
        let mut ents: Vec<&Group> = vec![];
        for g in &groups {
            if !ents.iter().any(|e| e.dim == g.dim && e.tag == g.tag) {
                ents.push(g);
            }
        }
        let mut counts = [0u64; 4];
        for g in &ents {
            counts[g.dim] += 1;
        }
        for (i, &n) in counts.iter().enumerate() {
            o.size(n);
            if i < 3 {
                o.sp();
            }
        }
        o.nl();
        for d in 0..4 {
            for g in ents.iter().filter(|g| g.dim == d) {
                o.int(g.tag);
                // points (boundaries of line meshes): one point, no bounding entities
                let bx: Vec<f64> = if d == 0 { lo.to_vec() } else { lo.iter().chain(hi.iter()).copied().collect() };
                for v in &bx {
                    o.sp();
                    o.dbl(*v);
                }
                o.sp();
                o.size(g.phys.len() as u64);
                for &p in &g.phys {
                    o.sp();
                    o.int(p);
                }
                if d > 0 {
                    o.sp();
                    o.size(0);
                }
                o.nl();
            }
        }
        o.binary = false;
        o.text("$EndEntities\n$Nodes\n");
        o.binary = binary;
        // all nodes in one block on the first cell entity
        o.size(1);
        o.sp();
        o.size(nv as u64);
        o.sp();
        o.size(1);
        o.sp();
        o.size(nv as u64);
        o.nl();
        o.int(dim as i64);
        o.sp();
        o.int(groups[0].tag);
        o.sp();
        o.int(0);
        o.sp();
        o.size(nv as u64);
        o.nl();
        for v in 0..nv {
            o.size(v as u64 + 1);
            o.nl();
        }
        for v in 0..nv {
            for d in 0..3 {
                if d > 0 {
                    o.sp();
                }
                o.dbl(x(v, d));
            }
            o.nl();
        }
        o.binary = false;
        o.text("$EndNodes\n$Elements\n");
        o.binary = binary;
        let total: usize = groups.iter().map(|g| g.cells.len()).sum();
        o.size(groups.len() as u64);
        o.sp();
        o.size(total as u64);
        o.sp();
        o.size(1);
        o.sp();
        o.size(total as u64);
        o.nl();
        let mut id = 0u64;
        for g in &groups {
            let k = group_kind(mesh, g.dim);
            o.int(g.dim as i64);
            o.sp();
            o.int(g.tag);
            o.sp();
            o.int(type_of(k));
            o.sp();
            o.size(g.cells.len() as u64);
            o.nl();
            for c in &g.cells {
                id += 1;
                o.size(id);
                for &v in c {
                    o.sp();
                    o.size(v as u64 + 1);
                }
                o.nl();
            }
        }
        o.binary = false;
        o.text("$EndElements\n");
    } else {
        o.binary = false;
        o.text(&format!("$Nodes\n{nv}\n"));
        o.binary = binary;
        for v in 0..nv {
            o.int(v as i64 + 1);
            for d in 0..3 {
                o.sp();
                o.dbl(x(v, d));
            }
            o.nl();
        }
        o.binary = false;
        o.text("$EndNodes\n$Elements\n");
        // an element in several physical groups is written once per group,
        // with the same element number (as Gmsh does)
        let mut lines: Vec<(Kind, i64, i64, &Vec<usize>, usize)> = vec![];
        let mut id = 0;
        for g in &groups {
            let k = group_kind(mesh, g.dim);
            for c in &g.cells {
                id += 1;
                if g.phys.is_empty() {
                    lines.push((k, 0, g.tag, c, id));
                }
                for &p in &g.phys {
                    lines.push((k, p, g.tag, c, id));
                }
            }
        }
        o.text(&format!("{}\n", lines.len()));
        o.binary = binary;
        if binary {
            // blocks of equal type
            let mut i = 0;
            while i < lines.len() {
                let k = lines[i].0;
                let j = (i..lines.len()).find(|&j| lines[j].0 != k).unwrap_or(lines.len());
                o.int(type_of(k));
                o.int((j - i) as i64);
                o.int(2);
                for l in &lines[i..j] {
                    o.int(l.4 as i64);
                    o.int(l.1);
                    o.int(l.2);
                    for &v in l.3 {
                        o.int(v as i64 + 1);
                    }
                }
                i = j;
            }
        } else {
            for l in &lines {
                o.text(&format!("{} {} 2 {} {}", l.4, type_of(l.0), l.1, l.2));
                for &v in l.3 {
                    o.text(&format!(" {}", v + 1));
                }
                o.text("\n");
            }
        }
        o.binary = false;
        o.text("$EndElements\n");
    }
    // element ids of the main cells (first occurrence)
    let mut elem_id = vec![0u64; ne];
    {
        let mut id = 0u64;
        for g in &groups {
            for i in 0..g.cells.len() {
                id += 1;
                if g.dim == dim {
                    elem_id[g.elems[i]] = id;
                }
            }
        }
    }
    let write_data = |o: &mut Out, f: &Field, nodal: bool| {
        let n = if nodal { nv } else { ne };
        let nc = match f.ncomp {
            1 => 1,
            2 | 3 => 3,
            _ => 9,
        };
        o.binary = false;
        let sec = if nodal { "NodeData" } else { "ElementData" };
        o.text(&format!("${sec}\n1\n\"{}\"\n1\n0.0\n3\n0\n{nc}\n{n}\n", f.name.replace('"', "'")));
        o.binary = binary;
        for i in 0..n {
            let id = if nodal { i as u64 + 1 } else { elem_id[i] };
            o.int(id as i64);
            for k in 0..nc {
                o.sp();
                o.dbl(if k < f.ncomp { f.data[i * f.ncomp + k] } else { 0.0 });
            }
            o.nl();
        }
        o.binary = false;
        if binary {
            o.text("\n");
        }
        o.text(&format!("$End{sec}\n"));
    };
    for f in point_data {
        if f.data.len() != nv * f.ncomp || f.ncomp > 9 {
            return Err(format!("point data '{}' must have {nv} rows and at most 9 components", f.name));
        }
        write_data(&mut o, f, true);
    }
    for f in cell_data {
        if f.data.len() != ne * f.ncomp || f.ncomp > 9 {
            return Err(format!("cell data '{}' must have {ne} rows and at most 9 components", f.name));
        }
        write_data(&mut o, f, false);
    }
    let _ = encode_tags; // tags are written as physical groups
    Ok(o.buf)
}

fn bbox(mesh: &Mesh) -> ([f64; 3], [f64; 3]) {
    let mut lo = [0.0f64; 3];
    let mut hi = [0.0f64; 3];
    for d in 0..mesh.gdim {
        lo[d] = f64::INFINITY;
        hi[d] = f64::NEG_INFINITY;
        for x in file_points(mesh) {
            lo[d] = lo[d].min(x[d]);
            hi[d] = hi[d].max(x[d]);
        }
    }
    (lo, hi)
}
