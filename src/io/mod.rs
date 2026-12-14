//! Mesh file readers and writers (Gmsh `.msh`, VTK `.vtk`/`.vtu`).
//!
//! Everything works on byte buffers: Python reads and writes the files, so the
//! same code serves CPython and Pyodide's in-memory filesystem. A reader
//! produces a [`Raw`] description of the file (all points, blocks of cells of
//! any dimension with their physical tags, fields); [`build`] turns it into a
//! linear skfemx [`Mesh`] with named boundaries and subdomains.

pub mod gmsh;
pub mod vtk;

use crate::mesh::{Mesh, Tags, NONE};
use crate::refcell::CellType;
use std::collections::{BTreeMap, HashMap};

/// scikit-fem's map between its hexahedron vertex order and the VTK / Gmsh
/// order: `t_file = t_skfem[HEX_MAPPING]`.
pub const HEX_MAPPING: [usize; 8] = [0, 3, 6, 2, 1, 5, 7, 4];
/// `t_skfem = t_file[INV_HEX_MAPPING]`
pub const INV_HEX_MAPPING: [usize; 8] = [0, 4, 3, 1, 7, 5, 2, 6];

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Kind {
    Vertex,
    Line,
    Tri,
    Quad,
    Tet,
    Hex,
    /// cells skfemx cannot represent (prisms, pyramids, polygons, ...)
    Other(u8),
}

impl Kind {
    pub fn dim(&self) -> usize {
        match self {
            Kind::Vertex => 0,
            Kind::Line => 1,
            Kind::Tri | Kind::Quad => 2,
            Kind::Tet | Kind::Hex => 3,
            Kind::Other(d) => *d as usize,
        }
    }
    pub fn ncorners(&self) -> usize {
        match self {
            Kind::Vertex => 1,
            Kind::Line => 2,
            Kind::Tri => 3,
            Kind::Quad | Kind::Tet => 4,
            Kind::Hex => 8,
            Kind::Other(_) => 0,
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Kind::Vertex => "vertex",
            Kind::Line => "line",
            Kind::Tri => "triangle",
            Kind::Quad => "quadrilateral",
            Kind::Tet => "tetrahedron",
            Kind::Hex => "hexahedron",
            Kind::Other(_) => "unsupported",
        }
    }
    pub fn cell(&self) -> Option<CellType> {
        match self {
            Kind::Line => Some(CellType::Line),
            Kind::Tri => Some(CellType::Tri),
            Kind::Quad => Some(CellType::Quad),
            Kind::Tet => Some(CellType::Tet),
            Kind::Hex => Some(CellType::Hex),
            _ => None,
        }
    }
    pub fn of_cell(c: CellType) -> Kind {
        match c {
            CellType::Line => Kind::Line,
            CellType::Tri => Kind::Tri,
            CellType::Quad => Kind::Quad,
            CellType::Tet => Kind::Tet,
            CellType::Hex => Kind::Hex,
        }
    }
}

/// Gmsh's hexahedron27 node order to VTK's (meshio's `_gmsh_to_meshio_order`):
/// VTK node `i` is Gmsh node `GMSH_TO_VTK_HEX27[i]`.
const GMSH_TO_VTK_HEX27: [usize; 27] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 9, 16, 18, 19, 17, 10, 12, 14, 15, 22, 23, 21, 24, 20, 25, 26];
/// scikit-fem's `HEX_MAPPING` for 27-node hexahedra (`skfem.io.meshio`):
/// `t_vtk = t_skfem[HEX27_MAPPING]`.
const HEX27_MAPPING: [usize; 27] = [0, 3, 6, 2, 1, 5, 7, 4, 10, 16, 14, 9, 12, 18, 17, 11, 8, 15, 19, 13, 20, 25, 22, 23, 21, 24, 26];

/// For each node of the skfemx (and scikit-fem) P2/Q2 element in local DOF
/// order, its position in the node list of a quadratic cell of a Gmsh
/// (`gmsh`) or VTK file; `None` for cells that are not read as quadratic
/// (serendipity and higher-order cells).
pub fn quadratic_order(kind: Kind, nn: usize, gmsh: bool) -> Option<Vec<usize>> {
    match (kind, nn) {
        (Kind::Tri, 6) | (Kind::Quad, 9) => Some((0..nn).collect()),
        (Kind::Tet, 10) => Some(if gmsh { vec![0, 1, 2, 3, 4, 5, 6, 7, 9, 8] } else { (0..10).collect() }),
        (Kind::Hex, 27) => {
            // skfem node j is VTK node inv[j]
            let mut inv = [0usize; 27];
            for (i, &m) in HEX27_MAPPING.iter().enumerate() {
                inv[m] = i;
            }
            let v: Vec<usize> = inv.to_vec();
            Some(if gmsh { v.iter().map(|&i| GMSH_TO_VTK_HEX27[i]).collect() } else { v })
        }
        _ => None,
    }
}

/// Physical tags of the elements of a block (0 means "no tag").
#[derive(Clone, Debug)]
pub enum BlockTags {
    None,
    /// every element has all of these tags (Gmsh 4 entities)
    PerBlock(Vec<i64>),
    /// one tag per element (Gmsh 2, VTK cell data)
    PerElement(Vec<i64>),
}

#[derive(Clone, Debug)]
pub struct Block {
    pub kind: Kind,
    /// number of elements
    pub n: usize,
    /// corner vertices (indices into `Raw::points`), `ncorners` per element
    pub conn: Vec<usize>,
    pub tags: BlockTags,
    /// element tags in the file (Gmsh), empty if unused
    pub ids: Vec<usize>,
    /// the file had higher-order cells; only the corners were kept
    pub high_order: bool,
    /// all nodes of supported quadratic cells (line3, tri6, quad9, tet10,
    /// hex27), in the local DOF order of the P2/Q2 element (`nloc` per
    /// element); empty otherwise
    pub nodes: Vec<usize>,
    /// additional (element, tag) pairs (Gmsh 2 elements in several groups)
    pub extra: Vec<(usize, i64)>,
}

/// A field: `data[i * ncomp + k]`.
#[derive(Clone, Debug)]
pub struct Field {
    pub name: String,
    pub ncomp: usize,
    pub data: Vec<f64>,
    /// integer values (affects the type written to files)
    pub int: bool,
}

#[derive(Default, Debug)]
pub struct Raw {
    pub points: Vec<[f64; 3]>,
    pub blocks: Vec<Block>,
    /// physical names by (dimension, tag)
    pub names: HashMap<(usize, i64), String>,
    pub point_data: Vec<Field>,
    /// fields over all cells of all blocks, in block order (VTK)
    pub cell_data: Vec<Field>,
    /// fields given per element tag (Gmsh `$ElementData`): rows follow `ids`
    pub elem_data: Vec<(Field, Vec<usize>)>,
    pub warnings: Vec<String>,
}

/// Fields that carry tags (physical groups, scikit-fem's encoding): read
/// even when the other point and cell data are skipped.
pub fn is_tag_field(name: &str) -> bool {
    name.starts_with("skfem:") || matches!(name, "gmsh:physical" | "gmsh:geometrical" | "CellEntityIds")
}

/// A mesh read from a file.
pub struct Out {
    pub mesh: Mesh,
    /// on the vertices of `mesh`
    pub point_data: Vec<Field>,
    /// on the elements of `mesh`
    pub cell_data: Vec<Field>,
    pub warnings: Vec<String>,
}

fn facet_kind(cell: CellType) -> Kind {
    match cell {
        CellType::Line => Kind::Vertex,
        CellType::Tri | CellType::Quad => Kind::Line,
        CellType::Tet => Kind::Tri,
        CellType::Hex => Kind::Quad,
    }
}

fn add_unique(w: &mut Vec<String>, s: String) {
    if !w.contains(&s) {
        w.push(s);
    }
}

/// Turn a file description into a skfemx mesh with tags.
///
/// * the cells of the highest dimension define the mesh (mixed types are an
///   error), lower-dimensional cells only carry boundary tags;
/// * triangle6, quad9, tetra10 and hexahedron27 cells make a quadratic mesh;
///   other higher-order cells (line3, serendipity quad8/hexahedron20, cubic
///   and higher) are read as their corners, with a warning;
/// * unused points are removed (the order of the others is kept);
/// * coordinates that vanish on all points are dropped down to the cell
///   dimension: z = 0 gives a planar 2D mesh, nonzero z a surface in 3D;
///   lines give 1D meshes, or curves in 2D/3D;
/// * hexahedra are permuted from the VTK/Gmsh to the scikit-fem order;
/// * physical tags of cells become subdomains, those of facets boundaries
///   and, in 3D meshes, those of line cells paths (unoriented);
///   scikit-fem's `skfem:s:` / `skfem:b:` / `skfem:p:` cell data are decoded.
pub fn build(raw: Raw, force: Option<Kind>) -> Result<Out, String> {
    let mut warnings = raw.warnings;
    let maxdim = raw.blocks.iter().filter(|b| b.n > 0).map(|b| b.kind.dim()).max().unwrap_or(0);
    let kind = match force {
        Some(k) => k,
        None => {
            if maxdim < 1 {
                return Err("no cells found: skfemx supports line, triangle, quadrilateral, tetrahedral \
                            and hexahedral meshes"
                    .into());
            }
            let mut kinds: Vec<Kind> = vec![];
            for b in raw.blocks.iter().filter(|b| b.n > 0 && b.kind.dim() == maxdim) {
                if !kinds.contains(&b.kind) {
                    kinds.push(b.kind);
                }
            }
            if let Some(k) = kinds.iter().find(|k| matches!(k, Kind::Other(_))) {
                let _ = k;
                return Err(format!(
                    "the mesh has {maxdim}D cells that skfemx does not support (e.g. prisms, pyramids or \
                     polygons); supported are triangles, quadrilaterals, tetrahedra and hexahedra"
                ));
            }
            if kinds.len() > 1 {
                return Err(format!(
                    "mixed meshes are not supported: the file has both {} and {} cells",
                    kinds[0].name(),
                    kinds[1].name()
                ));
            }
            kinds[0]
        }
    };
    let cell = kind.cell().ok_or_else(|| format!("cannot build a mesh of {} cells", kind.name()))?;
    if !raw.blocks.iter().any(|b| b.kind == kind && b.n > 0) {
        return Err(format!("the file has no {} cells", kind.name()));
    }
    let nloc = crate::element::Element::parse(Mesh::quadratic_spec(cell))?.nbfun();
    // quadratic mesh: every main cell is a supported quadratic cell
    let main: Vec<&Block> = raw.blocks.iter().filter(|b| b.kind == kind && b.n > 0).collect();
    let quadratic = main.iter().all(|b| b.nodes.len() == b.n * nloc);
    if raw.blocks.iter().any(|b| b.high_order && b.n > 0) && !quadratic {
        add_unique(
            &mut warnings,
            "the file has serendipity, higher-order or mixed-order cells: only their corner nodes are \
             read (skfemx reads triangle6, quad9, tetra10 and hexahedron27 cells as quadratic meshes)"
                .into(),
        );
    }
    let dim = cell.dim();
    let nvc = cell.nverts();
    // used points, renumbered in their original order
    let np = raw.points.len();
    let mut used = vec![false; np];
    for b in raw.blocks.iter().filter(|b| b.kind == kind) {
        for &v in &b.conn {
            if v >= np {
                return Err("a cell refers to a nonexistent node".into());
            }
            used[v] = true;
        }
    }
    let mut newid = vec![NONE; np];
    let mut keep = vec![];
    for v in 0..np {
        if used[v] {
            newid[v] = keep.len();
            keep.push(v);
        }
    }
    // geometric dimension: trailing coordinates that vanish on all nodes are
    // dropped, down to the cell dimension (curves in 2D/3D, surfaces in 3D)
    let mut ext = 0.0f64;
    let mut amax = [0.0f64; 3];
    let mut note = |x: &[f64; 3]| {
        for d in 0..3 {
            ext = ext.max(x[d].abs());
            amax[d] = amax[d].max(x[d].abs());
        }
    };
    for &v in &keep {
        note(&raw.points[v]);
    }
    if quadratic {
        for b in &main {
            for &v in &b.nodes {
                note(&raw.points[v]);
            }
        }
    }
    let mut gdim = 3;
    while gdim > dim && amax[gdim - 1] <= 1e-12 * ext.max(1.0) {
        gdim -= 1;
    }
    let mut p = Vec::with_capacity(keep.len() * gdim);
    for &v in &keep {
        p.extend_from_slice(&raw.points[v][..gdim]);
    }
    let mut t = vec![];
    // element offsets of each main block
    let mut main_off: Vec<Option<usize>> = vec![None; raw.blocks.len()];
    let mut ne = 0;
    for (bi, b) in raw.blocks.iter().enumerate() {
        if b.kind != kind {
            continue;
        }
        main_off[bi] = Some(ne);
        for e in 0..b.n {
            let c = &b.conn[e * nvc..(e + 1) * nvc];
            if cell == CellType::Hex {
                t.extend(INV_HEX_MAPPING.iter().map(|&i| newid[c[i]]));
            } else {
                t.extend(c.iter().map(|&v| newid[v]));
            }
        }
        ne += b.n;
    }
    let mut mesh = Mesh::new(cell, gdim, p, t)?;
    if quadratic {
        // node coordinates in the P2/Q2 DOF numbering
        let elem = crate::element::Element::parse(Mesh::quadratic_spec(cell))?;
        let dofs = crate::mesh::Dofs::new(&mesh, &elem);
        let mut doflocs = vec![0.0; dofs.n * gdim];
        let mut e = 0;
        for b in &main {
            for be in 0..b.n {
                for j in 0..nloc {
                    let g = dofs.element_dofs[e * nloc + j];
                    let x = raw.points[b.nodes[be * nloc + j]];
                    doflocs[g * gdim..(g + 1) * gdim].copy_from_slice(&x[..gdim]);
                }
                e += 1;
            }
        }
        mesh = mesh.with_quadratic(doflocs)?;
    }
    if cell == CellType::Hex && gdim == 3 {
        check_hex_orientation(&mesh, &mut warnings);
    }

    let name_of = |d: usize, tag: i64| raw.names.get(&(d, tag)).cloned().unwrap_or_else(|| tag.to_string());
    let mut tags = Tags::default();
    let each_tag = |b: &Block, e: usize, f: &mut dyn FnMut(i64)| match &b.tags {
        BlockTags::None => {}
        BlockTags::PerBlock(v) => v.iter().filter(|&&x| x != 0).for_each(|&x| f(x)),
        BlockTags::PerElement(v) => {
            if v[e] != 0 {
                f(v[e])
            }
        }
    };
    // subdomains
    for (bi, b) in raw.blocks.iter().enumerate() {
        if let Some(off) = main_off[bi] {
            for e in 0..b.n {
                each_tag(b, e, &mut |tag| tags.subdomains.entry(name_of(dim, tag)).or_default().push(off + e));
            }
            for &(e, tag) in &b.extra {
                tags.subdomains.entry(name_of(dim, tag)).or_default().push(off + e);
            }
        }
    }
    // boundaries
    let fk = facet_kind(cell);
    let mut missing = 0usize;
    for b in raw.blocks.iter().filter(|b| b.kind == fk && !matches!(b.tags, BlockTags::None)) {
        let nc = fk.ncorners();
        for e in 0..b.n {
            let mut found: Option<usize> = None;
            let mut looked = false;
            each_tag(b, e, &mut |tag| {
                if !looked {
                    looked = true;
                    let vs: Vec<usize> = b.conn[e * nc..(e + 1) * nc].iter().map(|&v| newid[v]).collect();
                    found = if vs.iter().any(|&v| v == NONE) { None } else { mesh.find_facet(&vs) };
                    if found.is_none() {
                        missing += 1;
                    }
                }
                if let Some(f) = found {
                    tags.boundaries.entry(name_of(dim - 1, tag)).or_default().push(f);
                }
            });
        }
    }

    // fields on the main cells
    let mut cell_data: Vec<Field> = vec![];
    if !raw.cell_data.is_empty() {
        let mut rows = Vec::with_capacity(ne);
        let mut off = 0;
        for (bi, b) in raw.blocks.iter().enumerate() {
            if main_off[bi].is_some() {
                rows.extend(off..off + b.n);
            }
            off += b.n;
        }
        for f in &raw.cell_data {
            if f.data.len() != off * f.ncomp {
                warnings.push(format!("cell data '{}' has the wrong length and was skipped", f.name));
                continue;
            }
            let data = rows.iter().flat_map(|&r| f.data[r * f.ncomp..(r + 1) * f.ncomp].iter().copied()).collect();
            cell_data.push(Field { name: f.name.clone(), ncomp: f.ncomp, data, int: f.int });
        }
        // physical tags given as cell data (meshio's VTK output, CellEntityIds)
        if let Some(phys) = raw.cell_data.iter().find(|f| f.ncomp == 1 && (f.name == "gmsh:physical" || f.name == "CellEntityIds")) {
            let mut off = 0;
            for (bi, b) in raw.blocks.iter().enumerate() {
                let vals = &phys.data[off..off + b.n];
                off += b.n;
                if let Some(o) = main_off[bi] {
                    for (e, &v) in vals.iter().enumerate() {
                        if v != 0.0 {
                            tags.subdomains.entry(name_of(dim, v as i64)).or_default().push(o + e);
                        }
                    }
                } else if b.kind == fk {
                    let nc = fk.ncorners();
                    for (e, &v) in vals.iter().enumerate() {
                        if v == 0.0 {
                            continue;
                        }
                        let vs: Vec<usize> = b.conn[e * nc..(e + 1) * nc].iter().map(|&v| newid[v]).collect();
                        match if vs.iter().any(|&v| v == NONE) { None } else { mesh.find_facet(&vs) } {
                            Some(f) => tags.boundaries.entry(name_of(dim - 1, v as i64)).or_default().push(f),
                            None => missing += 1,
                        }
                    }
                }
            }
        }
    }
    // tagged line cells of 3D meshes: paths (physical curves of Gmsh files)
    let mut missing_edges = 0usize;
    if dim == 3 {
        let emap = mesh.edge_map();
        let edge_of = |b: &Block, e: usize| {
            let (a, c) = (newid[b.conn[2 * e]], newid[b.conn[2 * e + 1]]);
            if a == NONE || c == NONE {
                None
            } else {
                emap.get(&[a.min(c), a.max(c)]).copied()
            }
        };
        let phys = raw.cell_data.iter().find(|f| f.ncomp == 1 && (f.name == "gmsh:physical" || f.name == "CellEntityIds"));
        let mut off = 0;
        for b in raw.blocks.iter() {
            if b.kind == Kind::Line {
                for e in 0..b.n {
                    let mut tags_e: Vec<i64> = vec![];
                    each_tag(b, e, &mut |tag| tags_e.push(tag));
                    tags_e.extend(b.extra.iter().filter(|x| x.0 == e).map(|x| x.1));
                    if let Some(f) = phys {
                        let v = f.data.get(off + e).copied().unwrap_or(0.0);
                        if v != 0.0 {
                            tags_e.push(v as i64);
                        }
                    }
                    if tags_e.is_empty() {
                        continue;
                    }
                    match edge_of(b, e) {
                        Some(ed) => {
                            for tag in tags_e {
                                tags.paths.entry(name_of(1, tag)).or_default().push(ed);
                            }
                        }
                        None => missing_edges += 1,
                    }
                }
            }
            off += b.n;
        }
    }
    if missing_edges > 0 {
        warnings.push(format!("{missing_edges} tagged line cell(s) are not edges of the mesh and were skipped"));
    }
    for b in raw.blocks.iter().filter(|b| b.kind == fk) {
        let nc = fk.ncorners();
        for &(e, tag) in &b.extra {
            let vs: Vec<usize> = b.conn[e * nc..(e + 1) * nc].iter().map(|&v| newid[v]).collect();
            if let Some(f) = if vs.iter().any(|&v| v == NONE) { None } else { mesh.find_facet(&vs) } {
                tags.boundaries.entry(name_of(dim - 1, tag)).or_default().push(f);
            }
        }
    }
    if missing > 0 {
        warnings.push(format!("{missing} tagged {} cell(s) are not facets of the mesh and were skipped", fk.name()));
    }
    for (f, ids) in &raw.elem_data {
        let mut idmap: HashMap<usize, usize> = HashMap::new();
        for (bi, b) in raw.blocks.iter().enumerate() {
            if let Some(o) = main_off[bi] {
                for (e, &id) in b.ids.iter().enumerate() {
                    idmap.insert(id, o + e);
                }
            }
        }
        let mut data = vec![f64::NAN; ne * f.ncomp];
        for (r, id) in ids.iter().enumerate() {
            if let Some(&e) = idmap.get(id) {
                data[e * f.ncomp..(e + 1) * f.ncomp].copy_from_slice(&f.data[r * f.ncomp..(r + 1) * f.ncomp]);
            }
        }
        cell_data.push(Field { name: f.name.clone(), ncomp: f.ncomp, data, int: f.int });
    }
    // scikit-fem's encoding of tags as cell data
    let mut rest = vec![];
    for f in cell_data {
        let parts: Vec<&str> = f.name.splitn(3, ':').collect();
        if parts.len() == 3 && parts[0] == "skfem" && f.ncomp == 1 {
            match parts[1] {
                "s" => {
                    let v: Vec<usize> = (0..ne).filter(|&e| f.data[e] != 0.0).collect();
                    tags.subdomains.insert(parts[2].to_string(), v);
                }
                "b" => {
                    let topo = mesh.topo();
                    let nfc = cell.nfacets();
                    let mut pairs: Vec<(usize, u8)> = vec![];
                    for e in 0..ne {
                        let bits = f.data[e] as i64;
                        if bits == 0 {
                            continue;
                        }
                        let lfs = skfem_local_facets(&mesh, e);
                        for (k, fv) in lfs.iter().enumerate().take(nfc) {
                            if bits & (1 << k) != 0 {
                                if let Some(fi) = mesh.find_facet(fv) {
                                    pairs.push((fi, (topo.f2t[fi][0] != e) as u8));
                                }
                            }
                        }
                    }
                    pairs.sort_unstable();
                    pairs.dedup_by_key(|x| x.0);
                    tags.boundaries.insert(parts[2].to_string(), pairs.iter().map(|x| x.0).collect());
                    tags.orientations.insert(parts[2].to_string(), pairs.iter().map(|x| x.1).collect());
                }
                "p" if dim == 3 => {
                    // bit k: local edge k (scikit-fem's reference edges); no orientation
                    let topo = mesh.topo();
                    let nec = cell.nedges();
                    let mut v = vec![];
                    for e in 0..ne {
                        let bits = f.data[e] as i64;
                        for k in 0..nec {
                            if bits & (1 << k) != 0 {
                                v.push(topo.t2e[e * nec + k]);
                            }
                        }
                    }
                    tags.paths.insert(parts[2].to_string(), v);
                }
                _ => {}
            }
            continue;
        }
        if matches!(f.name.as_str(), "gmsh:physical" | "gmsh:geometrical" | "CellEntityIds") {
            continue;
        }
        rest.push(f);
    }
    let mut point_data = vec![];
    for f in raw.point_data {
        if f.data.len() != np * f.ncomp {
            warnings.push(format!("point data '{}' has the wrong length and was skipped", f.name));
            continue;
        }
        let data = keep.iter().flat_map(|&v| f.data[v * f.ncomp..(v + 1) * f.ncomp].iter().copied()).collect();
        point_data.push(Field { name: f.name, ncomp: f.ncomp, data, int: f.int });
    }
    let mut final_tags = Tags::default();
    final_tags.subdomains = tags.subdomains;
    // orientation only for boundaries that came with one
    let mut bnd: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (k, v) in tags.boundaries {
        bnd.insert(k, v);
    }
    final_tags.boundaries = bnd;
    final_tags.orientations = tags.orientations;
    final_tags.paths = tags.paths;
    let mesh = mesh.with_tags(final_tags)?;
    Ok(Out { mesh, point_data, cell_data: rest, warnings })
}

fn check_hex_orientation(mesh: &Mesh, warnings: &mut Vec<String>) {
    let mut vals = vec![0.0; 8];
    let mut grads = vec![[0.0; 3]; 8];
    mesh.cell.geom_basis(&[0.5, 0.5, 0.5], &mut vals, &mut grads);
    let mut bad = 0;
    for e in 0..mesh.nelems() {
        let mut j = [[0.0; 3]; 3];
        for (i, &v) in mesh.cell_vertices(e).iter().enumerate() {
            for d in 0..3 {
                for k in 0..3 {
                    j[d][k] += mesh.p[v * 3 + d] * grads[i][k];
                }
            }
        }
        // scikit-fem's hexahedra place local vertex i at 1 - (reference
        // vertex i), so a correctly ordered element has det J < 0 (as
        // `MeshHex.init_tensor` meshes do)
        if crate::mesh::det3(&j) >= 0.0 {
            bad += 1;
        }
    }
    if bad > 0 {
        warnings.push(format!("{bad} hexahedra are inverted with respect to scikit-fem's vertex ordering"));
    }
}

/// Cells to write: the vertices of a facet in the order of the local facet of
/// its inside element (cyclic for quadrilaterals).
pub fn facet_vertices(mesh: &Mesh, f: usize, side: usize) -> Vec<usize> {
    let topo = mesh.topo();
    let side = if topo.f2t[f][side] == NONE { 0 } else { side };
    let (e, lf) = (topo.f2t[f][side], topo.f2t_local[f][side]);
    let tv = mesh.cell_vertices(e);
    mesh.cell.facets()[lf].iter().map(|&i| tv[i]).collect()
}

/// Element nodes in file (VTK or Gmsh) order: the vertices of linear
/// meshes, all P2/Q2 nodes (indices of `file_points`) of quadratic ones.
pub fn file_cell(mesh: &Mesh, e: usize, gmsh: bool) -> Vec<usize> {
    if mesh.quadratic.is_some() {
        let nodes = mesh.geometry().element_nodes(e);
        let order = quadratic_order(Kind::of_cell(mesh.cell), nodes.len(), gmsh).expect("quadratic cell");
        let mut out = vec![0; nodes.len()];
        for (j, &i) in order.iter().enumerate() {
            out[i] = nodes[j];
        }
        return out;
    }
    let tv = mesh.cell_vertices(e);
    if mesh.cell == CellType::Hex {
        HEX_MAPPING.iter().map(|&i| tv[i]).collect()
    } else {
        tv.to_vec()
    }
}

/// Points written to files: the vertices of linear meshes, all P2/Q2 nodes
/// of quadratic ones (the vertices first), padded to three coordinates.
pub fn file_points(mesh: &Mesh) -> Vec<[f64; 3]> {
    let g = mesh.geometry();
    (0..g.coords.len() / g.gdim).map(|n| g.node(n)).collect()
}

/// Vertices of the local facets of element `e` as scikit-fem numbers them:
/// scikit-fem sorts the vertices of each triangle (`MeshTri1.sort_t`), so
/// for triangles the local facets refer to the sorted vertices.
pub fn skfem_local_facets(mesh: &Mesh, e: usize) -> Vec<Vec<usize>> {
    let mut tv = mesh.cell_vertices(e).to_vec();
    if mesh.cell == CellType::Tri {
        tv.sort_unstable();
    }
    mesh.cell.facets().iter().map(|f| f.iter().map(|&i| tv[i]).collect()).collect()
}

/// scikit-fem's encoding of tags as integer cell data (`skfem:s:<name>`,
/// `skfem:b:<name>`, `skfem:p:<name>`), see `Mesh._encode_cell_data` in
/// scikit-fem.
pub fn encode_tags(mesh: &Mesh) -> Vec<Field> {
    let ne = mesh.nelems();
    let mut out = vec![];
    for (k, v) in &mesh.tags.subdomains {
        let mut d = vec![0.0; ne];
        for &e in v {
            d[e] = 1.0;
        }
        out.push(Field { name: format!("skfem:s:{k}"), ncomp: 1, data: d, int: true });
    }
    if !mesh.tags.boundaries.is_empty() {
        let topo = mesh.topo();
        for (k, v) in &mesh.tags.boundaries {
            let ori = mesh.tags.orientations.get(k);
            let mut d = vec![0i64; ne];
            for (i, &f) in v.iter().enumerate() {
                let mut side = ori.map_or(0, |o| o[i] as usize);
                if topo.f2t[f][side] == NONE {
                    side = 0;
                }
                let e = topo.f2t[f][side];
                let mut fv = topo.facets[f * topo.nvf..(f + 1) * topo.nvf].to_vec();
                fv.sort_unstable();
                let lf = skfem_local_facets(mesh, e)
                    .iter()
                    .position(|g| {
                        let mut g = g.clone();
                        g.sort_unstable();
                        g == fv
                    })
                    .unwrap_or(topo.f2t_local[f][side]);
                d[e] |= 1 << lf;
            }
            out.push(Field { name: format!("skfem:b:{k}"), ncomp: 1, data: d.iter().map(|&x| x as f64).collect(), int: true });
        }
    }
    if !mesh.tags.paths.is_empty() {
        // bit k: local edge k is on the path, in every cell sharing the edge
        // (the direction of oriented paths is not stored, as in scikit-fem)
        let topo = mesh.topo();
        let nec = mesh.cell.nedges();
        for (k, v) in &mesh.tags.paths {
            let mut on = vec![false; topo.edges.len()];
            for &e in v {
                on[e] = true;
            }
            let d: Vec<f64> = (0..ne)
                .map(|e| (0..nec).filter(|&le| on[topo.t2e[e * nec + le]]).map(|le| (1i64 << le) as f64).sum())
                .collect();
            out.push(Field { name: format!("skfem:p:{k}"), ncomp: 1, data: d, int: true });
        }
    }
    out
}

/// Byte cursor for formats mixing text and binary data.
pub struct Cursor<'a> {
    pub b: &'a [u8],
    pub pos: usize,
    pub binary: bool,
    pub big_endian: bool,
    /// size of `size_t` (Gmsh 4 binary) or of floats
    pub dsize: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Cursor { b, pos: 0, binary: false, big_endian: false, dsize: 8 }
    }
    pub fn eof(&self) -> bool {
        self.pos >= self.b.len()
    }
    pub fn skip_ws(&mut self) {
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    /// Next whitespace-delimited token.
    pub fn token(&mut self) -> Result<&'a str, String> {
        self.skip_ws();
        let s = self.pos;
        while self.pos < self.b.len() && !self.b[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
        if s == self.pos {
            return Err("unexpected end of file".into());
        }
        std::str::from_utf8(&self.b[s..self.pos]).map_err(|_| "invalid text in file".to_string())
    }
    /// Rest of the current line (without the newline), then moves past it.
    pub fn line(&mut self) -> Result<&'a str, String> {
        if self.eof() {
            return Err("unexpected end of file".into());
        }
        let s = self.pos;
        while self.pos < self.b.len() && self.b[self.pos] != b'\n' {
            self.pos += 1;
        }
        let e = self.pos;
        if self.pos < self.b.len() {
            self.pos += 1;
        }
        Ok(std::str::from_utf8(&self.b[s..e]).map_err(|_| "invalid text in file".to_string())?.trim_end_matches('\r'))
    }
    /// Next non-empty line, trimmed.
    pub fn next_line(&mut self) -> Result<&'a str, String> {
        loop {
            let l = self.line()?.trim();
            if !l.is_empty() {
                return Ok(l);
            }
        }
    }
    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.b.len() {
            return Err("unexpected end of binary data".into());
        }
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn word<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.bytes(N)?);
        if self.big_endian != cfg!(target_endian = "big") {
            a.reverse();
        }
        Ok(a)
    }
    pub fn bin_i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_ne_bytes(self.word::<4>()?))
    }
    pub fn bin_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_ne_bytes(self.word::<8>()?))
    }
    pub fn bin_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_ne_bytes(self.word::<8>()?))
    }
    pub fn parse<T: std::str::FromStr>(&mut self) -> Result<T, String> {
        let t = self.token()?;
        t.parse::<T>().map_err(|_| format!("cannot parse '{t}'"))
    }
    /// An `int` (ASCII token or 4 binary bytes).
    pub fn int(&mut self) -> Result<i64, String> {
        if self.binary {
            Ok(self.bin_i32()? as i64)
        } else {
            self.parse::<i64>()
        }
    }
    /// A `size_t` (ASCII token or `dsize` binary bytes).
    pub fn size(&mut self) -> Result<u64, String> {
        if self.binary {
            if self.dsize == 4 {
                Ok(self.bin_i32()? as u32 as u64)
            } else {
                self.bin_u64()
            }
        } else {
            self.parse::<u64>()
        }
    }
    /// A `double`.
    pub fn dbl(&mut self) -> Result<f64, String> {
        if self.binary {
            self.bin_f64()
        } else {
            let t = self.token()?;
            parse_f64(t)
        }
    }
    /// Move past the next occurrence of `pat` (and the rest of its line).
    pub fn skip_past(&mut self, pat: &[u8]) -> Result<(), String> {
        let rest = &self.b[self.pos..];
        match rest.windows(pat.len()).position(|w| w == pat) {
            Some(i) => {
                self.pos += i + pat.len();
                let _ = self.line();
                Ok(())
            }
            None => Err(format!("missing {}", String::from_utf8_lossy(pat))),
        }
    }
}

pub fn parse_f64(t: &str) -> Result<f64, String> {
    t.parse::<f64>().or_else(|_| {
        // Fortran-style exponents and special values
        let l = t.to_ascii_lowercase().replace('d', "e");
        match l.as_str() {
            "nan" | "-nan" => Ok(f64::NAN),
            "inf" | "infinity" => Ok(f64::INFINITY),
            "-inf" | "-infinity" => Ok(f64::NEG_INFINITY),
            _ => l.parse::<f64>().map_err(|_| format!("cannot parse number '{t}'")),
        }
    })
}

/// Format a float so that it reads back exactly.
pub fn fmt_f64(x: f64) -> String {
    if x.is_finite() {
        format!("{x:?}")
    } else if x.is_nan() {
        "nan".into()
    } else if x > 0.0 {
        "inf".into()
    } else {
        "-inf".into()
    }
}
