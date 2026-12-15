//! Bases (cell and facet integration) and batched assembly.

use crate::element::{Element, MapKind, Sparsity};
use crate::form::{CompiledForm, FormKind, Term};
pub use crate::geometry::{QTable, TabKind};
use crate::geometry::{push_forward, GeoTab, Geom, Needs};
use crate::refcell::CellType;
use crate::mesh::{Dofs, Mesh, NONE};
use crate::quadrature::{cell_rule, facet_rule};
use crate::partition::{Partition, Plan, SyncPtr};
use crate::sparse::Csr;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};


const CHUNK: usize = 128;

/// What a basis integrates over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemKind {
    Cell,
    Facet,
    /// edges of 3D cells (scikit-fem's `EdgeBasis`)
    Edge,
}

#[derive(Debug)]
pub struct Basis {
    pub mesh: Arc<Mesh>,
    pub elem: Arc<Element>,
    pub dofs: Arc<Dofs>,
    pub order: usize,
    pub kind: ItemKind,
    /// integration items: (cell, quadrature table; `NONE` on cell bases,
    /// meaning table 0). The table of a facet or edge item says which local
    /// entity of the cell it is (see `geometry::TabKind`).
    pub items: Vec<(usize, usize)>,
    /// facet and edge bases: the global facet (edge) of each item
    pub entities: Option<Vec<usize>>,
    /// facet bases: the side of the facets (0: `f2t[0]`, 1: `f2t[1]`)
    pub side: usize,
    pub tables: Vec<QTable>,
    /// sparsity patterns (with entry positions) of matrices assembled with
    /// `cache=True`, keyed by the address of the test basis
    pub patterns: Mutex<HashMap<usize, Arc<Plan>>>,
    /// assembly blocks of the items (built on first use)
    pub partition: OnceLock<Partition>,
}

/// Facet parametrisation scale `sqrt(det(A^T A))` of local facet `lf`.
fn facet_scale(cell: CellType, lf: usize) -> f64 {
    let (_, cols) = cell.facet_param(lf);
    if cols.is_empty() {
        1.0
    } else if cols.len() == 1 {
        norm(&cols[0])
    } else {
        let g11 = dot(&cols[0], &cols[0]);
        let g22 = dot(&cols[1], &cols[1]);
        let g12 = dot(&cols[0], &cols[1]);
        (g11 * g22 - g12 * g12).sqrt()
    }
}

impl Basis {
    pub fn new(mesh: Arc<Mesh>, elem: Arc<Element>, order: Option<usize>, facets: Option<Vec<usize>>) -> Result<Basis, String> {
        Basis::with_side(mesh, elem, order, facets, 0)
    }

    /// The default integration order and the DOFs, after checking the cell.
    fn setup(mesh: &Mesh, elem: &Element, order: Option<usize>) -> Result<(usize, Arc<Dofs>), String> {
        if elem.cell != mesh.cell {
            return Err(format!(
                "element cell type '{}' does not match mesh cell type '{}'",
                elem.cell.name(),
                mesh.cell.name()
            ));
        }
        // scikit-fem's maxdeg (degree * dim for Lagrange on quads/hexes)
        let maxdeg = elem.comps.iter().map(|c| c.scalar.maxdeg).max().unwrap();
        Ok((order.unwrap_or(2 * maxdeg), Arc::new(Dofs::new(mesh, elem))))
    }

    /// A basis of `kind` with the given items and tables (no cached
    /// patterns or partition yet).
    fn from_items(base: (Arc<Mesh>, Arc<Element>, Arc<Dofs>, usize), kind: ItemKind, items: Vec<(usize, usize)>, entities: Option<Vec<usize>>, side: usize, tables: Vec<QTable>) -> Basis {
        let (mesh, elem, dofs, order) = base;
        Basis { mesh, elem, dofs, order, kind, items, entities, side, tables, patterns: Mutex::new(HashMap::new()), partition: OnceLock::new() }
    }

    /// A facet basis integrating on side `side` of the facets (1: the
    /// element `f2t[1]`, which interior facets only have). The points of
    /// side 1 are those of side 0 in the same order, and the normal is that
    /// of side 0 (the outward normal of `f2t[0]`), as in scikit-fem, so that
    /// bases of both sides can be combined in one form.
    pub fn with_side(mesh: Arc<Mesh>, elem: Arc<Element>, order: Option<usize>, facets: Option<Vec<usize>>, side: usize) -> Result<Basis, String> {
        let (order, dofs) = Basis::setup(&mesh, &elem, order)?;
        let cell = mesh.cell;
        let Some(fs) = facets else {
            let r = cell_rule(cell, order);
            let items = (0..mesh.nelems()).map(|e| (e, NONE)).collect();
            let tables = vec![QTable::cell(r.points, r.weights)];
            return Ok(Basis::from_items((mesh, elem, dofs, order), ItemKind::Cell, items, None, 0, tables));
        };
        let topo = mesh.topo();
        for &f in &fs {
            if f >= topo.nfacets() {
                return Err(format!("facet index {f} out of range"));
            }
            if side > 1 || topo.f2t[f][side] == NONE {
                return Err(format!("facet {f} has no side {side}"));
            }
        }
        let r = facet_rule(cell.facet_type(), order);
        // side 0: one table per local facet
        let mut tables = vec![];
        for lf in 0..cell.nfacets() {
            let (a, cols) = cell.facet_param(lf);
            let scale = facet_scale(cell, lf);
            let points = r
                .points
                .iter()
                .map(|s| {
                    let mut x = a;
                    for (i, c) in cols.iter().enumerate() {
                        for d in 0..3 {
                            x[d] += s[i] * c[d];
                        }
                    }
                    x
                })
                .collect();
            let weights = r.weights.iter().map(|w| w * scale).collect();
            tables.push(QTable { points, weights, nref: cell.facet_normal(lf), kind: TabKind::Facet { lf, flip: false } });
        }
        if side == 0 {
            let items = fs.iter().map(|&f| (topo.f2t[f][0], topo.f2t_local[f][0])).collect();
            return Ok(Basis::from_items((mesh, elem, dofs, order), ItemKind::Facet, items, Some(fs), 0, tables));
        }
        // side 1: the points of side 0 mapped through the shared facet
        // vertices into the second element (exact: the reference facets
        // correspond affinely, or bilinearly for squares, through their
        // vertices), one table per local facet of side 0 and vertex map
        let side0 = tables;
        let nvc = cell.nverts();
        let mut keys: HashMap<(usize, [usize; 4]), usize> = HashMap::new();
        let mut tables: Vec<QTable> = vec![];
        let mut items = Vec::with_capacity(fs.len());
        let (mut vals, mut grads) = (vec![0.0; nvc], vec![[0.0; 3]; nvc]);
        let rv = cell.vertices();
        for &f in &fs {
            let (e0, lf0, e1, lf1) = (topo.f2t[f][0], topo.f2t_local[f][0], topo.f2t[f][1], topo.f2t_local[f][1]);
            let (t0, t1) = (mesh.cell_vertices(e0), mesh.cell_vertices(e1));
            // local vertex in e1 of each local vertex of e0 on the facet
            let mut map = [NONE; 4];
            for (k, &i) in cell.facets()[lf0].iter().enumerate() {
                map[k] = t1.iter().position(|&v| v == t0[i]).expect("conforming facet");
            }
            let ti = *keys.entry((lf0, map)).or_insert_with(|| {
                let fv0 = cell.facets()[lf0];
                let points = side0[lf0]
                    .points
                    .iter()
                    .map(|x0| {
                        cell.geom_basis(x0, &mut vals, &mut grads);
                        let mut x1 = [0.0; 3];
                        for (k, &i) in fv0.iter().enumerate() {
                            for d in 0..3 {
                                x1[d] += vals[i] * rv[map[k]][d];
                            }
                        }
                        x1
                    })
                    .collect();
                let scale = facet_scale(cell, lf1);
                let weights = r.weights.iter().map(|w| w * scale).collect();
                tables.push(QTable { points, weights, nref: cell.facet_normal(lf1), kind: TabKind::Facet { lf: lf1, flip: true } });
                tables.len() - 1
            });
            items.push((e1, ti));
        }
        Ok(Basis::from_items((mesh, elem, dofs, order), ItemKind::Facet, items, Some(fs), 1, tables))
    }

    /// An edge basis (3D meshes): the given edges, each integrated in one
    /// of its elements (the last in scikit-fem's order: of the elements with
    /// the edge as their highest local edge, the highest), from vertex
    /// `edges[e][0]` to `edges[e][1]`; `ori[i] == 1` reverses the tangent.
    pub fn on_edges(mesh: Arc<Mesh>, elem: Arc<Element>, order: Option<usize>, edges: Vec<usize>, ori: Option<Vec<u8>>) -> Result<Basis, String> {
        let (order, dofs) = Basis::setup(&mesh, &elem, order)?;
        let cell = mesh.cell;
        if cell.dim() != 3 {
            return Err("EdgeBasis requires a mesh with three-dimensional elements; use FacetBasis for the edges of a \
                        two-dimensional mesh."
                .into());
        }
        if ori.as_ref().is_some_and(|o| o.len() != edges.len()) {
            return Err("edge orientations have the wrong length".into());
        }
        let topo = mesh.topo();
        let nec = cell.nedges();
        if edges.iter().any(|&e| e >= topo.edges.len()) {
            return Err("edge index out of range".into());
        }
        let mut parent = vec![(NONE, NONE); topo.edges.len()];
        for le in 0..nec {
            for e in 0..mesh.nelems() {
                parent[topo.t2e[e * nec + le]] = (e, le);
            }
        }
        let r = facet_rule(crate::refcell::FacetType::Line, order);
        let rv = cell.vertices();
        let mut keys: HashMap<(usize, bool, bool), usize> = HashMap::new();
        let mut tables: Vec<QTable> = vec![];
        let mut items = Vec::with_capacity(edges.len());
        for (i, &ed) in edges.iter().enumerate() {
            let (e, le) = parent[ed];
            let ev = cell.edges()[le];
            let swap = mesh.cell_vertices(e)[ev[0]] != topo.edges[ed][0];
            let rev = ori.as_ref().is_some_and(|o| o[i] == 1);
            let ti = *keys.entry((le, swap, rev)).or_insert_with(|| {
                let (a, b) = if swap { (rv[ev[1]], rv[ev[0]]) } else { (rv[ev[0]], rv[ev[1]]) };
                let tref = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let points = r.points.iter().map(|s| [a[0] + s[0] * tref[0], a[1] + s[0] * tref[1], a[2] + s[0] * tref[2]]).collect();
                let tsign = if rev { -1.0 } else { 1.0 };
                tables.push(QTable { points, weights: r.weights.clone(), nref: [0.0; 3], kind: TabKind::Edge { tref, tsign } });
                tables.len() - 1
            });
            items.push((e, ti));
        }
        if tables.is_empty() {
            // no edges: a table for the number of points
            let pts = r.points.iter().map(|s| [s[0], 0.0, 0.0]).collect();
            tables.push(QTable { points: pts, weights: r.weights.clone(), nref: [0.0; 3], kind: TabKind::Edge { tref: [1.0, 0.0, 0.0], tsign: 1.0 } });
        }
        Ok(Basis::from_items((mesh, elem, dofs, order), ItemKind::Edge, items, Some(edges), 0, tables))
    }

    pub fn nq(&self) -> usize {
        self.tables[0].points.len()
    }
    pub fn table(&self, item: usize) -> usize {
        let ti = self.items[item].1;
        if ti == NONE {
            0
        } else {
            ti
        }
    }
    pub fn is_facet(&self) -> bool {
        self.kind == ItemKind::Facet
    }
    /// Two bases integrate over the same points (in the same order): the
    /// same mesh, order, kind and integration entities, whichever side of
    /// the facets each takes its traces from.
    pub fn compatible(&self, other: &Basis) -> bool {
        Arc::ptr_eq(&self.mesh, &other.mesh)
            && self.order == other.order
            && self.kind == other.kind
            && match self.kind {
                ItemKind::Cell => self.items == other.items,
                _ => self.entities == other.entities,
            }
    }
    /// The same cells and tables item by item (not only the same points).
    pub fn same_items(&self, other: &Basis) -> bool {
        std::ptr::eq(self, other) || (self.items == other.items && self.side == other.side && self.kind == other.kind)
    }
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: &[f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// Reference basis tables of an element on a quadrature table.
struct RefTab {
    /// per component: vals[q * ns + s], grads[q * ns + s] (empty for
    /// Piola components)
    vals: Vec<Vec<f64>>,
    grads: Vec<Vec<[f64; 3]>>,
    /// Piola components: vvals[(q * ns + s) * vd + b], vjac likewise
    /// (empty for the others)
    vvals: Vec<Vec<f64>>,
    vjac: Vec<Vec<[f64; 3]>>,
}

fn ref_tables(elem: &Element, tab: &QTable) -> RefTab {
    let mut rt = RefTab { vals: vec![], grads: vec![], vvals: vec![], vjac: vec![] };
    for c in &elem.comps {
        let ns = c.scalar.nbfun();
        let nq = tab.points.len();
        if c.piola {
            let vd = c.vdim;
            let mut v = vec![0.0; nq * ns * vd];
            let mut g = vec![[0.0; 3]; nq * ns * vd];
            c.scalar.tabulate_vec(&tab.points, &mut v, &mut g);
            rt.vals.push(vec![]);
            rt.grads.push(vec![]);
            rt.vvals.push(v);
            rt.vjac.push(g);
            continue;
        }
        let mut v = vec![0.0; nq * ns];
        let mut g = vec![[0.0; 3]; nq * ns];
        c.scalar.tabulate(&tab.points, &mut v, &mut g);
        rt.vals.push(v);
        rt.grads.push(g);
        rt.vvals.push(vec![]);
        rt.vjac.push(vec![]);
    }
    rt
}

/// The Piola tables of the Piola components ([`crate::geometry::piola_forward`]),
/// empty for the others.
fn phys_piola(elem: &Element, rt: &[RefTab], basis: &Basis, items: &[usize], geom: &Geom, want: [bool; crate::geometry::PIOLA_SLOTS], out: &mut Vec<Vec<f64>>) {
    let nq = basis.nq();
    out.resize(elem.comps.len(), vec![]);
    for (ci, c) in elem.comps.iter().enumerate() {
        if !c.piola {
            out[ci].clear();
            continue;
        }
        let ns = c.scalar.nbfun();
        crate::geometry::piola_forward(
            c.map(),
            geom,
            items.len(),
            nq,
            ns,
            c.vdim,
            |r| &rt[basis.table(items[r])].vvals[ci],
            |r| &rt[basis.table(items[r])].vjac[ci],
            want,
            &mut out[ci],
        );
    }
}

/// Physical derivatives of every component: `grads[c][(r * nq + q) * ns + s]`.
fn phys_grads(elem: &Element, rt: &[RefTab], basis: &Basis, items: &[usize], geom: &Geom, out: &mut Vec<Vec<[f64; 3]>>) -> Result<(), String> {
    let nq = basis.nq();
    let (gdim, tdim) = (basis.mesh.gdim, basis.mesh.tdim());
    out.resize(elem.comps.len(), vec![]);
    for (ci, c) in elem.comps.iter().enumerate() {
        if c.piola {
            out[ci].clear();
            continue;
        }
        let ns = c.scalar.nbfun();
        push_forward(c.map(), geom, gdim, tdim, items.len(), nq, ns, |r| &rt[basis.table(items[r])].grads[ci], &mut out[ci])?;
    }
    Ok(())
}

/// Geometry of a batch of items of a basis.
fn geometry(basis: &Basis, items: &[usize], gtabs: &[GeoTab], needs: Needs, g: &mut Geom) {
    crate::geometry::compute(&basis.mesh, items.len(), |r| basis.items[items[r]], &basis.tables, gtabs, needs, g)
}

/// Work buffers of the element loop.
#[derive(Default)]
struct Scratch {
    geom: Geom,
    /// geometry of the other item sets (see `other_items`)
    ogeom: Vec<Geom>,
    ug: Vec<Vec<[f64; 3]>>,
    vg: Vec<Vec<[f64; 3]>>,
    fg: Vec<Vec<Vec<[f64; 3]>>>,
    /// Piola tables of the trial, test and field bases
    up: Vec<Vec<f64>>,
    vp: Vec<Vec<f64>>,
    fp: Vec<Vec<Vec<f64>>>,
    regs: Vec<f64>,
    tv: Vec<Vec<f64>>,
    tu: Vec<Vec<f64>>,
    k: Vec<f64>,
    h: Vec<f64>,
    kg: Vec<f64>,
    cv: Vec<f64>,
}

/// A field interpolated from a dof vector on some basis over the same mesh.
pub struct Field<'a> {
    pub basis: &'a Basis,
    pub x: &'a [f64],
}

/// Quadrature-point data: `ncomp` components of `nitems * nq` values each,
/// in the item order of the basis being assembled (scikit-fem's
/// `(..., nelems, nqp)` layout, leading indices flattened).
#[derive(Clone, Copy)]
pub struct QArg<'a> {
    pub data: &'a [f64],
    pub ncomp: usize,
}

struct Prepared<'a> {
    basis: &'a Basis,
    gtabs: Vec<GeoTab>,
    needs: Needs,
}

fn geom_tables(basis: &Basis, hess: bool) -> Vec<GeoTab> {
    basis.tables.iter().map(|t| GeoTab::new(&basis.mesh, &t.points, hess)).collect()
}

/// Tables of basis data: one per element component for component-sparse
/// components (all vector components share the scalar table), one per
/// (component, vector index) for dense components.
struct Layout {
    /// `tid[c][k]`
    tid: Vec<Vec<usize>>,
    /// per table: (component, `Some(k)` for dense tables, rows: the scalar
    /// function `s` of each row for sparse tables, the local DOF `j` for
    /// dense ones)
    tabs: Vec<(usize, Option<usize>, Vec<usize>)>,
}

impl Layout {
    fn new(elem: &Element) -> Layout {
        let mut tid = vec![];
        let mut tabs = vec![];
        for (c, comp) in elem.comps.iter().enumerate() {
            match comp.sparsity {
                Sparsity::PerComponent => {
                    tid.push(vec![tabs.len(); comp.vdim]);
                    tabs.push((c, None, (0..comp.scalar.nbfun()).collect()));
                }
                Sparsity::Dense => {
                    let rows: Vec<usize> = (0..elem.local.len()).filter(|&j| elem.local[j].comp == c).collect();
                    tid.push((0..comp.vdim).map(|k| tabs.len() + k).collect());
                    for k in 0..comp.vdim {
                        tabs.push((c, Some(k), rows.clone()));
                    }
                }
            }
        }
        Layout { tid, tabs }
    }
}

/// Output of assembling one chunk.

pub enum Assembled {
    Matrix(Csr),
    Vector(Vec<f64>),
    Scalar(f64),
    /// pointwise values, `(noutputs, nitems, nq)`
    Points(Vec<f64>),
}

/// Outputs of a form grouped by (test component, trial component): each group
/// is a small dense coefficient matrix C[d][e](q) over derivative indices
/// d, e (0 = value, 1.. = partial derivatives).
struct Group {
    /// test and trial table (see `Layout`; NONE: no trial function)
    vt: usize,
    ut: usize,
    /// derivative range of the test function: dlo .. dlo + nd
    dlo: usize,
    nd: usize,
    /// (test derivative d, trial derivative e, output index)
    entries: Vec<(usize, usize, usize)>,
    /// local index of the basis function of each row of the test (trial) table
    vj: Vec<usize>,
    uj: Vec<usize>,
    /// first column of this group in its block's H matrix
    off: usize,
}

/// Groups sharing a test table: one product Tv * [H_g1 | H_g2 | ...].
struct Block {
    vt: usize,
    dlo: usize,
    nd: usize,
    groups: std::ops::Range<usize>,
    /// total number of columns (trial functions over all groups)
    ncols: usize,
}

struct Groups {
    list: Vec<Group>,
    blocks: Vec<Block>,
    vused: Vec<bool>,
    uused: Vec<bool>,
}

fn build_groups(form: &CompiledForm, uelem: &Element, velem: &Element, ul: &Layout, vl: &Layout, smap: &[usize]) -> Result<Groups, String> {
    // local DOF of each row of the table of (c, k)
    let locals = |elem: &Element, lay: &Layout, c: usize, k: usize| -> Result<Vec<usize>, String> {
        let (_, dense, rows) = &lay.tabs[lay.tid[c][k]];
        if dense.is_some() {
            return Ok(rows.clone());
        }
        let ns = elem.comps[c].scalar.nbfun();
        let mut j = vec![NONE; ns];
        for (i, ld) in elem.local.iter().enumerate() {
            if ld.comp == c && ld.k == k {
                j[ld.s] = i;
            }
        }
        if j.contains(&NONE) {
            return Err("internal error: incomplete local dofs of a component".into());
        }
        Ok(j)
    };
    let arg = |t: &Option<Term>| match *t {
        Some(Term::Arg { c, k, d, .. }) => Some((c as usize, k as usize, d as usize)),
        _ => None,
    };
    let mut keys: Vec<(usize, usize, usize, usize)> = vec![];
    let mut list: Vec<Group> = vec![];
    for (oi, o) in form.outputs.iter().enumerate() {
        let Some((vc, vk, d)) = arg(&o.test) else { continue };
        let (uc, uk, e) = arg(&o.trial).unwrap_or((NONE, NONE, 0));
        // the (compacted) table slots of the derivatives
        let (d, e) = (smap[d], smap[e]);
        let key = (vc, vk, uc, uk);
        let gi = match keys.iter().position(|x| *x == key) {
            Some(i) => i,
            None => {
                keys.push(key);
                list.push(Group {
                    vt: vl.tid[vc][vk],
                    ut: if uc == NONE { NONE } else { ul.tid[uc][uk] },
                    dlo: d,
                    nd: 0,
                    entries: vec![],
                    vj: locals(velem, vl, vc, vk)?,
                    uj: if uc == NONE { vec![] } else { locals(uelem, ul, uc, uk)? },
                    off: 0,
                });
                list.len() - 1
            }
        };
        list[gi].entries.push((d, e, oi));
    }
    for g in &mut list {
        let lo = g.entries.iter().map(|x| x.0).min().unwrap();
        let hi = g.entries.iter().map(|x| x.0).max().unwrap();
        g.dlo = lo;
        g.nd = hi - lo + 1;
    }
    // blocks: groups of the same test (component, vector index), stably sorted
    // so that each block is contiguous; the derivative range is their union
    // (a handful of groups: a stable insertion sort, which also keeps a
    // stable-sort instantiation out of the WebAssembly binary)
    let mut order: Vec<usize> = (0..list.len()).collect();
    let kk = |i: usize| (keys[i].0, keys[i].1);
    for i in 1..order.len() {
        let mut j = i;
        while j > 0 && kk(order[j - 1]) > kk(order[j]) {
            order.swap(j - 1, j);
            j -= 1;
        }
    }
    let mut sorted: Vec<Group> = Vec::with_capacity(list.len());
    let mut skeys = vec![];
    for &i in &order {
        skeys.push((keys[i].0, keys[i].1));
    }
    let mut taken: Vec<Option<Group>> = list.into_iter().map(Some).collect();
    for &i in &order {
        sorted.push(taken[i].take().unwrap());
    }
    let mut list = sorted;
    let mut blocks: Vec<Block> = vec![];
    let mut i = 0;
    while i < list.len() {
        let mut j = i;
        while j < list.len() && skeys[j] == skeys[i] {
            j += 1;
        }
        let lo = list[i..j].iter().map(|g| g.dlo).min().unwrap();
        let hi = list[i..j].iter().map(|g| g.dlo + g.nd).max().unwrap();
        let mut off = 0;
        for g in &mut list[i..j] {
            g.off = off;
            off += g.uj.len().max(1);
        }
        blocks.push(Block { vt: list[i].vt, dlo: lo, nd: hi - lo, groups: i..j, ncols: off });
        i = j;
    }
    let mut vused = vec![false; vl.tabs.len()];
    let mut uused = vec![false; ul.tabs.len()];
    for g in &list {
        vused[g.vt] = true;
        if g.ut != NONE {
            uused[g.ut] = true;
        }
    }
    Ok(Groups { list, blocks, vused, uused })
}

// ---------------------------------------------------------------------------
// Reference-tensor assembly on affine cells

/// How the physical quantities of a table follow from the reference ones.
#[derive(Clone, Copy)]
enum QKind {
    /// scalar H1 table: reference quantities value, d/dxi_0, ...
    H1,
    /// vector component `k` of a Piola-mapped element with `vd` components:
    /// reference quantities (component b, value or d/dxi_a)
    Piola(MapKind, usize, usize),
}

/// A (test table, trial table) block of an [`AffinePlan`].
struct AffineGroup {
    vj: Vec<usize>,
    uj: Vec<usize>,
    /// (test table kind, trial table kind, test slot, trial slot, constant
    /// coefficient): the groups of the vector components of Piola elements
    /// share their DOFs and reference tensors and are merged
    entries: Vec<(QKind, QKind, usize, usize, f64)>,
    nrv: usize,
    nru: usize,
    /// `r[(rv * nru + ru) * nvs * nus + i * nus + j] = sum_q w_q Qv_i[rv] Qu_j[ru]`
    r: Vec<f64>,
    /// the same sums of absolute values (the scale of their rounding error)
    rabs: Vec<f64>,
    /// the (rv, ru) with a nonzero reference block
    pairs: Vec<(usize, usize)>,
}

/// Bilinear forms with constant coefficients on affine cells: every
/// physical quantity of a basis function (value, gradient, Piola value,
/// div, curl) is a linear combination of reference quantities with
/// coefficients from `J`, `J^-1` and `det J` that are constant on the
/// element, so the element matrix is `K = sum_{r, r'} C[r, r'] R[r, r']`
/// with reference tensors `R` computed once and the small matrix `C` per
/// element (the reference-tensor contraction of FFC).
struct AffinePlan {
    groups: Vec<AffineGroup>,
    nv: usize,
    nu: usize,
    dim: usize,
}

/// The reference quantities of table row `s` (scalar function) of component
/// `c` at point `q`: `out[r]`.
fn ref_quantities(elem: &Element, rt: &RefTab, c: usize, s: usize, q: usize, tdim: usize, out: &mut Vec<f64>) {
    out.clear();
    let comp = &elem.comps[c];
    let ns = comp.scalar.nbfun();
    if comp.piola {
        let vd = comp.vdim;
        for b in 0..vd {
            out.push(rt.vvals[c][(q * ns + s) * vd + b]);
            out.extend((0..tdim).map(|a| rt.vjac[c][(q * ns + s) * vd + b][a]));
        }
    } else {
        out.push(rt.vals[c][q * ns + s]);
        out.extend((0..tdim).map(|a| rt.grads[c][q * ns + s][a]));
    }
}

/// The most reference quantities of a table (3 components x (value + 3
/// derivatives)).
const NREF: usize = 12;

/// The coefficients of physical slot `d` (see `Term::Arg`) in the
/// reference quantities, `out[r]`, on an element with Jacobian `j`, inverse
/// `inv` (`inv[e][d] = d xi_e / d x_d`) and signed determinant `det`.
fn slot_coefs(kind: QKind, d: usize, j: &[[f64; 3]; 3], inv: &[[f64; 3]; 3], det: f64, t: usize, out: &mut [f64; NREF]) {
    *out = [0.0; NREF];
    let mut put = |r: usize, c: f64| out[r] += c;
    let n = 1 + t;
    match kind {
        QKind::H1 => {
            if d == 0 {
                put(0, 1.0);
            } else {
                (0..t).for_each(|a| put(1 + a, inv[a][d - 1]));
            }
        }
        QKind::Piola(map, k, vd) => {
            let contra = map == MapKind::ContravariantPiola;
            match d {
                0 => {
                    for b in 0..vd {
                        put(b * n, if contra { j[k][b] / det } else { inv[b][k] });
                    }
                }
                1..=3 => {
                    for b in 0..vd {
                        let f = if contra { j[k][b] / det } else { inv[b][k] };
                        (0..t).for_each(|e| put(b * n + 1 + e, f * inv[e][d - 1]));
                    }
                }
                4 => (0..vd).for_each(|b| put(b * n + 1 + b, 1.0 / det)),
                _ if vd == 2 => {
                    put(n + 1, 1.0 / det);
                    put(2, -1.0 / det);
                }
                _ => {
                    // curl_a = sum_c J[a][c] curl_ref_c / det
                    let a = d - 5;
                    let terms: [[(usize, usize, f64); 2]; 3] = [[(2, 1, 1.0), (1, 2, -1.0)], [(0, 2, 1.0), (2, 0, -1.0)], [(1, 0, 1.0), (0, 1, -1.0)]];
                    for (c, tc) in terms.iter().enumerate() {
                        for &(b, al, sg) in tc {
                            put(b * n + 1 + al, sg * j[a][c] / det);
                        }
                    }
                }
            }
        }
    }
}

impl AffinePlan {
    fn prepare(form: &CompiledForm, ubasis: &Basis, vbasis: &Basis, ul: &Layout, vl: &Layout, urt: &[RefTab], vrt: &[RefTab]) -> Option<AffinePlan> {
        let mesh = &vbasis.mesh;
        let dim = mesh.tdim();
        if form.kind != FormKind::Bilinear
            || !form.terms.is_empty()
            || vbasis.kind != ItemKind::Cell
            || !ubasis.same_items(vbasis)
            || !mesh.affine()
            || mesh.gdim != dim
            || vbasis.tables.len() != 1
            || ubasis.tables.len() != 1
            || vbasis.tables[0].points != ubasis.tables[0].points
        {
            return None;
        }
        for b in [ubasis, vbasis] {
            for c in &b.elem.comps {
                let ok = (c.map() == MapKind::Identity && c.sparsity == Sparsity::PerComponent) || c.piola;
                if !ok {
                    return None;
                }
            }
        }
        // the constant coefficients
        let mut regs = vec![];
        form.eval(1, &mut regs, |_, _| unreachable!("constant coefficients"));
        let ident: Vec<usize> = (0..crate::geometry::PIOLA_SLOTS).collect();
        let groups = build_groups(form, &ubasis.elem, &vbasis.elem, ul, vl, &ident).ok()?;
        let tab = &vbasis.tables[0];
        let kind = |elem: &Element, lay: &Layout, t: usize| -> QKind {
            let (c, k, _) = lay.tabs[t];
            let comp = &elem.comps[c];
            if comp.piola {
                QKind::Piola(comp.map(), k.unwrap(), comp.vdim)
            } else {
                QKind::H1
            }
        };
        let nref = |q: QKind| match q {
            QKind::H1 => 1 + dim,
            QKind::Piola(_, _, vd) => vd * (1 + dim),
        };
        // the scalar function of each table row
        let srow = |elem: &Element, lay: &Layout, t: usize, js: &[usize]| -> Vec<usize> {
            match lay.tabs[t].1 {
                None => (0..js.len()).collect(),
                Some(_) => js.iter().map(|&j| elem.local[j].s).collect(),
            }
        };
        let mut out = vec![];
        for g in &groups.list {
            if g.ut == NONE {
                return None;
            }
            let (vk, uk) = (kind(&vbasis.elem, vl, g.vt), kind(&ubasis.elem, ul, g.ut));
            let (nrv, nru) = (nref(vk), nref(uk));
            let (vc, uc) = (vl.tabs[g.vt].0, ul.tabs[g.ut].0);
            let entries: Vec<(QKind, QKind, usize, usize, f64)> = g.entries.iter().map(|&(d, e, oi)| (vk, uk, d, e, regs[form.outputs[oi].reg as usize])).collect();
            // a group of the same DOFs (another vector component of a Piola
            // element): the same reference tensors
            if let Some(prev) = out.iter_mut().find(|p: &&mut AffineGroup| p.vj == g.vj && p.uj == g.uj && p.nrv == nrv && p.nru == nru) {
                prev.entries.extend(entries);
                continue;
            }
            let (vs, us) = (srow(&vbasis.elem, vl, g.vt, &g.vj), srow(&ubasis.elem, ul, g.ut, &g.uj));
            let (nvs, nus) = (vs.len(), us.len());
            let mut r = vec![0.0; nrv * nru * nvs * nus];
            let mut rabs = vec![0.0; nrv * nru * nvs * nus];
            let (mut qv, mut qu) = (vec![], vec![]);
            let mut qvs = vec![0.0; nvs * nrv];
            let mut qus = vec![0.0; nus * nru];
            for (q, &w) in tab.weights.iter().enumerate() {
                for (i, &s) in vs.iter().enumerate() {
                    ref_quantities(&vbasis.elem, &vrt[0], vc, s, q, dim, &mut qv);
                    qvs[i * nrv..(i + 1) * nrv].copy_from_slice(&qv);
                }
                for (jj, &s) in us.iter().enumerate() {
                    ref_quantities(&ubasis.elem, &urt[0], uc, s, q, dim, &mut qu);
                    qus[jj * nru..(jj + 1) * nru].copy_from_slice(&qu);
                }
                for rv in 0..nrv {
                    for ru in 0..nru {
                        let o = (rv * nru + ru) * nvs * nus;
                        for i in 0..nvs {
                            let a = w * qvs[i * nrv + rv];
                            if a == 0.0 {
                                continue;
                            }
                            for jj in 0..nus {
                                let x = a * qus[jj * nru + ru];
                                r[o + i * nus + jj] += x;
                                rabs[o + i * nus + jj] += x.abs();
                            }
                        }
                    }
                }
            }
            let pairs = (0..nrv * nru).filter(|&p| r[p * nvs * nus..(p + 1) * nvs * nus].iter().any(|&x| x != 0.0)).map(|p| (p / nru, p % nru)).collect();
            out.push(AffineGroup { vj: g.vj.clone(), uj: g.uj.clone(), entries, nrv, nru, r, rabs, pairs });
        }
        Some(AffinePlan { groups: out, nv: vbasis.elem.nbfun(), nu: ubasis.elem.nbfun(), dim })
    }

    /// The element matrix of cell `e` (before the entity transformations).
    /// Entries within the rounding error of their contraction (`|K_ij| <=
    /// 8 eps sum |C| |R|`, e.g. couplings that vanish by symmetry on
    /// structured meshes, which the per-point path computes as exact zeros)
    /// are set to zero.
    fn element(&self, mesh: &Mesh, e: usize, k: &mut Vec<f64>, cbuf: &mut Vec<f64>, kabs: &mut Vec<f64>, kall: &mut Vec<f64>) {
        let dim = self.dim;
        let tv = mesh.cell_vertices(e);
        let x0 = mesh.vertex(tv[0]);
        let mut j = [[0.0; 3]; 3];
        for b in 0..dim {
            let xb = mesh.vertex(tv[b + 1]);
            for a in 0..dim {
                j[a][b] = xb[a] - x0[a];
            }
        }
        let (det, inv) = crate::geometry::square_inverse(&j, dim);
        let ad = det.abs();
        k.clear();
        k.resize(self.nv * self.nu, 0.0);
        // the rounding bounds of the entries
        kall.clear();
        kall.resize(self.nv * self.nu, 0.0);
        let (mut mv, mut mu) = ([0.0; NREF], [0.0; NREF]);
        for g in &self.groups {
            let nc = g.nrv * g.nru;
            // C and the sums of the absolute values of its terms
            cbuf.clear();
            cbuf.resize(2 * nc, 0.0);
            for &(vk, uk, d, e2, a) in &g.entries {
                slot_coefs(vk, d, &j, &inv, det, dim, &mut mv);
                slot_coefs(uk, e2, &j, &inv, det, dim, &mut mu);
                for (rv, &cv) in mv.iter().enumerate().take(g.nrv) {
                    if cv == 0.0 {
                        continue;
                    }
                    let f = a * ad * cv;
                    for (ru, &cu) in mu.iter().enumerate().take(g.nru) {
                        if cu != 0.0 {
                            cbuf[rv * g.nru + ru] += f * cu;
                            cbuf[nc + rv * g.nru + ru] += (f * cu).abs();
                        }
                    }
                }
            }
            // the block of the group, contiguous, then added (the groups of
            // the vector components of Piola elements share their DOFs)
            let (nvs, nus) = (g.vj.len(), g.uj.len());
            let nb = nvs * nus;
            kabs.clear();
            kabs.resize(2 * nb, 0.0);
            let (kb, kab) = kabs.split_at_mut(nb);
            for &(rv, ru) in &g.pairs {
                let c = cbuf[rv * g.nru + ru];
                let ca = cbuf[nc + rv * g.nru + ru];
                if ca == 0.0 {
                    continue;
                }
                let o = (rv * g.nru + ru) * nb;
                for ((x, xa), (r, ra)) in kb.iter_mut().zip(kab.iter_mut()).zip(g.r[o..o + nb].iter().zip(&g.rabs[o..o + nb])) {
                    *x += c * r;
                    *xa += ca * ra;
                }
            }
            for (i, &vi) in g.vj.iter().enumerate() {
                let row = &mut k[vi * self.nu..(vi + 1) * self.nu];
                let arow = &mut kall[vi * self.nu..(vi + 1) * self.nu];
                for (jj, &uj) in g.uj.iter().enumerate() {
                    row[uj] += kb[i * nus + jj];
                    arow[uj] += kab[i * nus + jj];
                }
            }
        }
        for (x, a) in k.iter_mut().zip(kall.iter()) {
            if x.abs() <= 8.0 * f64::EPSILON * a {
                *x = 0.0;
            }
        }
    }
}

/// What the geometry has to provide for a form on a basis.
fn needs_of(form: &CompiledForm, bases: &[&Basis]) -> Needs {
    let full = bases.iter().any(|b| b.elem.comps.iter().any(|c| c.map() != MapKind::Identity));
    let cell = bases[0].kind == ItemKind::Cell;
    Needs {
        full,
        tangent: form.uses(|t| matches!(t, Term::T(_))),
        cell_normal: cell && form.uses(|t| matches!(t, Term::N(_))),
        facet_sign: false,
        hess: false,
    }
}

/// The index in `others` of the geometry of the items of `b` (added if new),
/// or `NONE` if `b` has the items of the test basis `v`.
fn other_items<'a>(others: &mut Vec<Prepared<'a>>, b: &'a Basis, v: &Basis, needs: Needs) -> usize {
    if b.same_items(v) {
        return NONE;
    }
    if let Some(i) = others.iter().position(|p| p.basis.same_items(b)) {
        return i;
    }
    // gradients only (and the Jacobian for non-identity maps)
    others.push(Prepared { basis: b, gtabs: geom_tables(b, false), needs: Needs { full: needs.full, ..Default::default() } });
    others.len() - 1
}

pub fn assemble(
    form: &CompiledForm,
    ubasis: &Basis,
    vbasis: &Basis,
    fields: &[Field],
    cache: bool,
) -> Result<Assembled, String> {
    assemble_with(form, ubasis, vbasis, fields, &[], cache)
}

/// Values of a pointwise form (`FormKind::Pointwise`) at the quadrature
/// points of `basis`: `(noutputs, nitems, nq)`.
pub fn evaluate_pointwise(form: &CompiledForm, basis: &Basis, fields: &[Field], qdata: &[QArg]) -> Result<Vec<f64>, String> {
    if form.kind != FormKind::Pointwise {
        return Err("not a pointwise form".into());
    }
    match assemble_with(form, basis, basis, fields, qdata, false)? {
        Assembled::Points(v) => Ok(v),
        _ => unreachable!(),
    }
}

/// `assemble` with quadrature-point data (`Term::QData`).
pub fn assemble_with(
    form: &CompiledForm,
    ubasis: &Basis,
    vbasis: &Basis,
    fields: &[Field],
    qdata: &[QArg],
    cache: bool,
) -> Result<Assembled, String> {
    if !ubasis.compatible(vbasis) {
        return Err("trial and test bases must share the mesh, the integration order and the integration items \
                    (cells, facets or edges)"
            .into());
    }
    for f in fields {
        if !Arc::ptr_eq(&f.basis.mesh, &vbasis.mesh) {
            return Err("interpolated fields must live on the same mesh".into());
        }
        if f.x.len() != f.basis.dofs.n {
            return Err(format!("field has length {}, expected {}", f.x.len(), f.basis.dofs.n));
        }
    }
    if let Some(m) = form.max_field() {
        if m >= fields.len() {
            return Err("form refers to a missing field".into());
        }
    }
    {
        let len = vbasis.items.len() * vbasis.nq();
        for q in qdata {
            if q.data.len() != q.ncomp * len {
                return Err(format!(
                    "quadrature data has {} values, expected {} x {} items x {} points",
                    q.data.len(),
                    q.ncomp,
                    vbasis.items.len(),
                    vbasis.nq()
                ));
            }
        }
        for t in form.terms.iter().map(|x| x.1) {
            if let Term::QData { a, c } = t {
                match qdata.get(a as usize) {
                    None => return Err("form refers to missing quadrature data".into()),
                    Some(q) if c as usize >= q.ncomp => return Err("quadrature data component out of range".into()),
                    _ => {}
                }
            }
        }
    }
    let mesh = &vbasis.mesh;
    let (gdim, tdim) = (mesh.gdim, mesh.tdim());
    let kind = vbasis.kind;
    if form.uses(|t| matches!(t, Term::N(_))) && kind != ItemKind::Facet && !(kind == ItemKind::Cell && gdim == tdim + 1) {
        return Err("w.n is only available on a FacetBasis, or on curves in 2D and surfaces in 3D".into());
    }
    if form.uses(|t| matches!(t, Term::T(_))) && kind != ItemKind::Edge && !(kind == ItemKind::Cell && tdim == 1 && gdim > 1) {
        return Err("w.t is only available on an EdgeBasis and on cell bases of curves in 2D and 3D".into());
    }
    // the derivative slots a component provides (see `Term::Arg`)
    let slot_ok = |c: &crate::element::Component, d: usize| -> Result<(), String> {
        if !c.piola {
            if d > gdim {
                return Err("the element does not provide div/curl tables; use the gradient".into());
            }
            return Ok(());
        }
        let ok = match (c.map(), d) {
            (_, 0) => true,
            (_, 1..=3) => {
                if !mesh.affine() {
                    return Err("the gradient of H(div)/H(curl) functions is only available on affine cells (straight-sided \
                                simplices); use div() or curl()"
                        .into());
                }
                d <= gdim
            }
            (MapKind::ContravariantPiola, 4) => true,
            (MapKind::CovariantPiola, 5) => true,
            (MapKind::CovariantPiola, 6 | 7) => gdim == 3,
            _ => false,
        };
        if ok {
            Ok(())
        } else {
            Err(format!("the {:?} element provides no {} (H(div) elements have div, H(curl) elements curl)", c.map(), if d == 4 { "div" } else { "curl" }))
        }
    };
    for (role, b) in [(0u8, ubasis), (1u8, vbasis)] {
        for o in &form.outputs {
            let t = if role == 0 { o.trial } else { o.test };
            if let Some(Term::Arg { c, k, d, .. }) = t {
                let comps = &b.elem.comps;
                if c as usize >= comps.len() || k as usize >= comps[c as usize].vdim {
                    return Err("form arguments do not match the element".into());
                }
                slot_ok(&comps[c as usize], d as usize)?;
            }
        }
        for c in &b.elem.comps {
            if !matches!(c.map(), MapKind::Identity | MapKind::ContravariantPiola | MapKind::CovariantPiola) {
                return Err(format!("the {:?} map is not implemented yet", c.map()));
            }
            if c.piola && gdim != tdim {
                return Err("H(div)/H(curl) elements on curves and surfaces embedded in a higher dimension are not supported".into());
            }
        }
    }
    for t in form.terms.iter().map(|x| x.1) {
        if let Term::Field { f, c, d, .. } = t {
            let comps = &fields[f as usize].basis.elem.comps;
            if c as usize >= comps.len() {
                return Err("form fields do not match the element".into());
            }
            slot_ok(&comps[c as usize], d as usize).map_err(|e| if comps[c as usize].piola { e } else { "fields provide values and gradients only".into() })?;
            if comps[c as usize].piola && gdim != tdim {
                return Err("H(div)/H(curl) elements on curves and surfaces embedded in a higher dimension are not supported".into());
            }
        }
    }

    let nq = vbasis.nq();
    // reference tables per quadrature table
    let urt: Vec<RefTab> = ubasis.tables.iter().map(|t| ref_tables(&ubasis.elem, t)).collect();
    let vrt_own: Vec<RefTab>;
    let vrt: &[RefTab] = if std::ptr::eq(ubasis, vbasis) {
        &urt
    } else {
        vrt_own = vbasis.tables.iter().map(|t| ref_tables(&vbasis.elem, t)).collect();
        &vrt_own
    };
    // A field is evaluated on its own basis' items if that basis has the
    // same points as the test basis (e.g. the other side of the facets),
    // otherwise on the items of the test basis (traces of cell fields).
    let fbases: Vec<&Basis> = fields
        .iter()
        .map(|f| if f.basis.compatible(vbasis) { f.basis } else { vbasis })
        .collect();
    let frt: Vec<Vec<RefTab>> = fields
        .iter()
        .zip(&fbases)
        .map(|(f, eb)| eb.tables.iter().map(|t| ref_tables(&f.basis.elem, t)).collect())
        .collect();
    let mut nbases = vec![vbasis, ubasis];
    nbases.extend(fields.iter().map(|f| f.basis));
    let needs = needs_of(form, &nbases);
    let prep = Prepared { basis: vbasis, gtabs: geom_tables(vbasis, needs.hess), needs };
    // the other item sets (of the trial basis and of fields): their geometry
    // is computed separately; `other_of[b]` indexes `others`
    let mut others: Vec<Prepared> = vec![];
    let uother = other_items(&mut others, ubasis, vbasis, needs);
    let fother: Vec<usize> = fbases.iter().map(|&b| other_items(&mut others, b, vbasis, needs)).collect();

    let (ulay, vlay) = (Layout::new(&ubasis.elem), Layout::new(&vbasis.elem));
    // derivative slots of the tables: value and the gdim partial derivatives
    // (H1), or with Piola components the slots of `PIOLA_SLOTS` the form
    // uses (value, gradient, div, curl), renumbered contiguously
    let any_piola = nbases.iter().any(|b| b.elem.comps.iter().any(|c| c.piola));
    let mut used = [false; crate::geometry::PIOLA_SLOTS];
    if any_piola {
        used[0] = true;
        let outs = form.outputs.iter().flat_map(|o| [o.test, o.trial]).flatten();
        for t in form.terms.iter().map(|x| x.1).chain(outs) {
            if let Term::Arg { d, .. } | Term::Field { d, .. } = t {
                used[d as usize] = true;
            }
        }
    } else {
        used[..=gdim].iter_mut().for_each(|u| *u = true);
    }
    let mut smap = [NONE; crate::geometry::PIOLA_SLOTS];
    let mut nd_all = 0;
    for (d, &u) in used.iter().enumerate() {
        if u {
            smap[d] = nd_all;
            nd_all += 1;
        }
    }
    let groups = build_groups(form, &ubasis.elem, &vbasis.elem, &ulay, &vlay, &smap)?;
    // handwritten kernel of a predefined form (skfemx.models), if it applies
    let kprep = crate::model_kernels::prepare(form, ubasis, vbasis);
    // otherwise reference tensors on affine cells, if the coefficients are constant
    let aprep = if kprep.is_none() { AffinePlan::prepare(form, ubasis, vbasis, &ulay, &vlay, &urt, vrt) } else { None };
    // the gradient slots of the H1 tables: (raw slot, table slot)
    let gslots: Vec<(usize, usize)> = (1..=gdim).filter(|&d| used[d]).map(|d| (d, smap[d])).collect();
    // the Piola slots to compute (gradients: affine cells only, checked above)
    let piola_want = used;

    let nitems = vbasis.items.len();

    // Element matrices / vectors of `items` are passed to `sink(item, local)`;
    // functionals return the sum over the items.
    // Buffers are reused across the chunks of one job: allocating them per
    // chunk made threads contend in the allocator (mmap/munmap of large
    // blocks), which cost more than the work itself.
    let work = |items: &[usize], sc: &mut Scratch, sink: &mut dyn FnMut(usize, &[f64])| -> f64 {
        if let Some(kp) = &kprep {
            for &it in items {
                kp.element(vbasis, vbasis.items[it].0, &mut sc.k, &mut sc.h);
                sink(it, &sc.k);
            }
            return 0.0;
        }
        if let Some(ap) = &aprep {
            let (nu, nv) = (ubasis.elem.nbfun(), vbasis.elem.nbfun());
            for &it in items {
                let e = vbasis.items[it].0;
                ap.element(mesh, e, &mut sc.k, &mut sc.h, &mut sc.kg, &mut sc.cv);
                vbasis.elem.transform_rows(&vbasis.mesh, e, &mut sc.k, nu);
                ubasis.elem.transform_cols(&ubasis.mesh, e, &mut sc.k, nv);
                sink(it, &sc.k);
            }
            return 0.0;
        }
        let Scratch { geom, ogeom, ug, vg, fg, up, vp, fp, regs, tv, tu, k, h, kg, cv } = sc;
        geometry(prep.basis, items, &prep.gtabs, prep.needs, geom);
        let geom = &*geom;
        ogeom.resize_with(others.len(), Geom::default);
        for (o, g) in others.iter().zip(ogeom.iter_mut()) {
            geometry(o.basis, items, &o.gtabs, o.needs, g);
        }
        let ogeom = &*ogeom;
        let geom_of = |i: usize| if i == NONE { geom } else { &ogeom[i] };
        // the maps were checked above: push_forward cannot fail here
        phys_grads(&ubasis.elem, &urt, ubasis, items, geom_of(uother), ug).unwrap();
        let ug = &*ug;
        let vg = if std::ptr::eq(ubasis, vbasis) {
            ug
        } else {
            phys_grads(&vbasis.elem, vrt, vbasis, items, geom, vg).unwrap();
            &*vg
        };
        fg.resize(fields.len(), vec![]);
        for (i, ((f, rt), g)) in fields.iter().zip(&frt).zip(fg.iter_mut()).enumerate() {
            phys_grads(&f.basis.elem, rt, fbases[i], items, geom_of(fother[i]), g).unwrap();
        }
        let fg = &*fg;
        if any_piola {
            phys_piola(&ubasis.elem, &urt, ubasis, items, geom_of(uother), piola_want, up);
            if !std::ptr::eq(ubasis, vbasis) {
                phys_piola(&vbasis.elem, vrt, vbasis, items, geom, piola_want, vp);
            }
            fp.resize(fields.len(), vec![]);
            for (i, ((f, rt), p)) in fields.iter().zip(&frt).zip(fp.iter_mut()).enumerate() {
                phys_piola(&f.basis.elem, rt, fbases[i], items, geom_of(fother[i]), piola_want, p);
            }
        }
        let up = &*up;
        let vp = if std::ptr::eq(ubasis, vbasis) { up } else { &*vp };
        let fp = &*fp;
        let len = items.len() * nq;
        form.eval(len, regs, |t, out| match *t {
            Term::X(i) => {
                for (o, x) in out.iter_mut().zip(&geom.x) {
                    *o = x[i as usize];
                }
            }
            Term::N(i) => {
                for (o, n) in out.iter_mut().zip(&geom.n) {
                    *o = n[i as usize];
                }
            }
            Term::T(i) => {
                for (o, t) in out.iter_mut().zip(&geom.t) {
                    *o = t[i as usize];
                }
            }
            Term::H => out.copy_from_slice(&geom.h),
            Term::QData { a, c } => {
                // read-only, in the item order of the basis: a copy per item
                let q = &qdata[a as usize];
                let base = c as usize * nitems * nq;
                for (r, &it) in items.iter().enumerate() {
                    out[r * nq..(r + 1) * nq].copy_from_slice(&q.data[base + it * nq..base + (it + 1) * nq]);
                }
            }
            Term::Field { f, c, k, d } => {
                let fb = fields[f as usize].basis;
                let fx = fields[f as usize].x;
                let elem = &fb.elem;
                let ns = elem.comps[c as usize].scalar.nbfun();
                let nb = fb.dofs.nbfun;
                out.fill(0.0);
                let eb = fbases[f as usize];
                let mut lc = vec![];
                for (r, &it) in items.iter().enumerate() {
                    let cell = eb.items[it].0;
                    let edofs = &fb.dofs.element_dofs[cell * nb..(cell + 1) * nb];
                    let rv = &frt[f as usize][eb.table(it)].vals[c as usize];
                    // the coefficients of the untransformed basis functions
                    let transformed = !elem.transforms.is_empty();
                    if transformed {
                        lc.clear();
                        lc.extend(edofs.iter().map(|&g| fx[g]));
                        elem.transform_coefs(&fb.mesh, cell, &mut lc);
                    }
                    if elem.comps[c as usize].piola {
                        // every basis function of the component has all components
                        let vd = elem.comps[c as usize].vdim;
                        let pt = &fp[f as usize][c as usize];
                        const S: usize = crate::geometry::PIOLA_SLOTS;
                        for (j, ld) in elem.local.iter().enumerate() {
                            if ld.comp != c as usize {
                                continue;
                            }
                            let coef = if transformed { lc[j] } else { fx[edofs[j]] };
                            for q in 0..nq {
                                out[r * nq + q] += coef * pt[(((r * nq + q) * ns + ld.s) * vd + k as usize) * S + d as usize];
                            }
                        }
                        continue;
                    }
                    for (j, ld) in elem.local.iter().enumerate() {
                        if ld.comp != c as usize || ld.k != k as usize {
                            continue;
                        }
                        let coef = if transformed { lc[j] } else { fx[edofs[j]] };
                        for q in 0..nq {
                            let phi = if d == 0 {
                                rv[q * ns + ld.s]
                            } else {
                                fg[f as usize][c as usize][(r * nq + q) * ns + ld.s][d as usize - 1]
                            };
                            out[r * nq + q] += coef * phi;
                        }
                    }
                }
            }
            Term::Arg { .. } => unreachable!("arguments never appear in coefficient tapes"),
        });
        let reg = |o: &crate::form::Output| &regs[o.reg as usize * len..(o.reg as usize + 1) * len];
        // per table: test data tv[t][(row * nd_all + d) * nq + q] and trial
        // data tu[t][(d * nq + q) * nrows + row], d = 0 value, 1.. derivatives
        // (rows: scalar functions of sparse tables, local DOFs of dense ones)
        let entry = |elem: &Element, lay: &Layout, it: usize, t: usize| -> (usize, usize, usize, usize) {
            let (c, _, ref rows) = lay.tabs[t];
            let _ = it;
            (c, elem.comps[c].scalar.nbfun(), rows.len(), t)
        };
        // scalar function of a table row (NONE: the row vanishes in this component)
        fn src(elem: &Element, lay: &Layout, t: usize, row: usize) -> usize {
            let (_, dense, ref rows) = lay.tabs[t];
            match dense {
                None => rows[row],
                Some(k) => {
                    let ld = &elem.local[rows[row]];
                    if ld.k == k {
                        ld.s
                    } else {
                        NONE
                    }
                }
            }
        }
        const S: usize = crate::geometry::PIOLA_SLOTS;
        // the rows of a table of a Piola component: tab[(row, d, q)] of
        // vector component k
        let piola_rows = |elem: &Element, lay: &Layout, pt: &Vec<Vec<f64>>, r: usize, t: usize, mut put: &mut dyn FnMut(usize, usize, usize, f64)| {
            let (c, Some(k), ref rows) = lay.tabs[t] else { unreachable!() };
            let ns = elem.comps[c].scalar.nbfun();
            let vd = elem.comps[c].vdim;
            let p = &pt[c];
            for (row, &j) in rows.iter().enumerate() {
                let s = elem.local[j].s;
                for q in 0..nq {
                    let b = (((r * nq + q) * ns + s) * vd + k) * S;
                    for d in 0..S {
                        if smap[d] != NONE {
                            put(row, smap[d], q, p[b + d]);
                        }
                    }
                }
            }
            let _ = &mut put;
        };
        let tab_test = |elem: &Element, lay: &Layout, rt: &[RefTab], gr: &Vec<Vec<[f64; 3]>>, pt: &Vec<Vec<f64>>, it: usize, r: usize, t: usize, out: &mut Vec<f64>| {
            let (c, ns, nrows, _) = entry(elem, lay, it, t);
            if elem.comps[c].piola {
                out.clear();
                out.resize(nrows * nd_all * nq, 0.0);
                piola_rows(elem, lay, pt, r, t, &mut |row, d, q, x| out[(row * nd_all + d) * nq + q] = x);
                return;
            }
            let rv = &rt[vbasis.table(it)].vals[c][..nq * ns];
            let g = &gr[c][r * nq * ns..(r + 1) * nq * ns];
            let dense = lay.tabs[t].1.is_some();
            if dense {
                out.clear();
            }
            out.resize(nrows * nd_all * nq, 0.0);
            for row in 0..nrows {
                let s = if dense { src(elem, lay, t, row) } else { row };
                if s == NONE {
                    continue;
                }
                let o = &mut out[row * nd_all * nq..(row + 1) * nd_all * nq];
                for q in 0..nq {
                    o[q] = rv[q * ns + s];
                }
                for &(d, sd) in &gslots {
                    for q in 0..nq {
                        o[sd * nq + q] = g[q * ns + s][d - 1];
                    }
                }
            }
        };
        let tab_trial = |elem: &Element, lay: &Layout, rt: &[RefTab], gr: &Vec<Vec<[f64; 3]>>, pt: &Vec<Vec<f64>>, it: usize, r: usize, t: usize, out: &mut Vec<f64>| {
            let (c, ns, nrows, _) = entry(elem, lay, it, t);
            if elem.comps[c].piola {
                out.clear();
                out.resize(nd_all * nq * nrows, 0.0);
                piola_rows(elem, lay, pt, r, t, &mut |row, d, q, x| out[(d * nq + q) * nrows + row] = x);
                return;
            }
            let rv = &rt[ubasis.table(it)].vals[c][..nq * ns];
            let g = &gr[c][r * nq * ns..(r + 1) * nq * ns];
            out.resize(nd_all * nq * nrows, 0.0);
            if lay.tabs[t].1.is_none() {
                out[..nq * ns].copy_from_slice(&rv[..nq * ns]);
                for &(d, sd) in &gslots {
                    let o = &mut out[sd * nq * ns..(sd + 1) * nq * ns];
                    for (oi, gi) in o.iter_mut().zip(g) {
                        *oi = gi[d - 1];
                    }
                }
                return;
            }
            out.fill(0.0);
            for row in 0..nrows {
                let s = src(elem, lay, t, row);
                if s == NONE {
                    continue;
                }
                for q in 0..nq {
                    out[q * nrows + row] = rv[q * ns + s];
                    for &(d, sd) in &gslots {
                        out[(sd * nq + q) * nrows + row] = g[q * ns + s][d - 1];
                    }
                }
            }
        };
        tv.resize(vlay.tabs.len(), vec![]);
        tu.resize(ulay.tabs.len(), vec![]);
        let w_of = |r: usize| &geom.w[r * nq..(r + 1) * nq];
        match form.kind {
            FormKind::Bilinear => {
                let (nu, nv) = (ubasis.elem.nbfun(), vbasis.elem.nbfun());
                k.clear();
                k.resize(nv * nu, 0.0);
                for (r, &it) in items.iter().enumerate() {
                    for t in 0..tv.len() {
                        if groups.vused[t] {
                            tab_test(&vbasis.elem, &vlay, vrt, vg, vp, it, r, t, &mut tv[t]);
                        }
                    }
                    for t in 0..tu.len() {
                        if groups.uused[t] {
                            tab_trial(&ubasis.elem, &ulay, &urt, ug, up, it, r, t, &mut tu[t]);
                        }
                    }
                    let w = w_of(r);
                    k.fill(0.0);
                    for blk in &groups.blocks {
                        let kl = blk.nd * nq;
                        let ncols = blk.ncols;
                        // H[(d - dlo, q)][off_g + s] = sum_e w(q) a_de(q) dpsi_s/de(q)
                        h.clear();
                        h.resize(kl * ncols, 0.0);
                        for g in &groups.list[blk.groups.clone()] {
                            let nus = g.uj.len();
                            let tuc = &tu[g.ut];
                            for &(d, e, oi) in &g.entries {
                                let a = &reg(&form.outputs[oi])[r * nq..(r + 1) * nq];
                                for q in 0..nq {
                                    let cw = w[q] * a[q];
                                    let row0 = ((d - blk.dlo) * nq + q) * ncols + g.off;
                                    let row = &mut h[row0..row0 + nus];
                                    let src = &tuc[(e * nq + q) * nus..(e * nq + q + 1) * nus];
                                    for (hs, us) in row.iter_mut().zip(src) {
                                        *hs += cw * us;
                                    }
                                }
                            }
                        }
                        // Kb = Tv[:, dlo.., :] H: (nvs x kl) (kl x ncols)
                        let nvs = groups.list[blk.groups.start].vj.len();
                        kg.clear();
                        kg.resize(nvs * ncols, 0.0);
                        let tvc = &tv[blk.vt];
                        crate::direct::kernels::gemm_small(nvs, ncols, kl, &tvc[blk.dlo * nq..], nd_all * nq, h, kg);
                        for g in &groups.list[blk.groups.clone()] {
                            for (sv, &i) in g.vj.iter().enumerate() {
                                let ki = &mut k[i * nu..(i + 1) * nu];
                                let kr = &kg[sv * ncols + g.off..sv * ncols + g.off + g.uj.len()];
                                for (su, &j) in g.uj.iter().enumerate() {
                                    ki[j] += kr[su];
                                }
                            }
                        }
                    }
                    // the entity transformations of the test and trial bases
                    vbasis.elem.transform_rows(&vbasis.mesh, vbasis.items[it].0, k, nu);
                    ubasis.elem.transform_cols(&ubasis.mesh, ubasis.items[it].0, k, nv);
                    sink(it, &k);
                }
                0.0
            }
            FormKind::Linear => {
                let nv = vbasis.elem.nbfun();
                let b = k;
                b.clear();
                b.resize(nv, 0.0);
                for (r, &it) in items.iter().enumerate() {
                    for t in 0..tv.len() {
                        if groups.vused[t] {
                            tab_test(&vbasis.elem, &vlay, vrt, vg, vp, it, r, t, &mut tv[t]);
                        }
                    }
                    let w = w_of(r);
                    b.fill(0.0);
                    for g in &groups.list {
                        let kl = g.nd * nq;
                        cv.clear();
                        cv.resize(kl, 0.0);
                        for &(d, _, oi) in &g.entries {
                            let a = &reg(&form.outputs[oi])[r * nq..(r + 1) * nq];
                            for q in 0..nq {
                                cv[(d - g.dlo) * nq + q] += w[q] * a[q];
                            }
                        }
                        let tvc = &tv[g.vt];
                        for (sv, &i) in g.vj.iter().enumerate() {
                            let arow = &tvc[(sv * nd_all + g.dlo) * nq..(sv * nd_all + g.dlo) * nq + kl];
                            let mut acc = 0.0;
                            for (x, y) in arow.iter().zip(cv.iter()) {
                                acc += x * y;
                            }
                            b[i] += acc;
                        }
                    }
                    vbasis.elem.transform_rows(&vbasis.mesh, vbasis.items[it].0, b, 1);
                    sink(it, &b);
                }
                0.0
            }
            FormKind::Functional => {
                let a = reg(&form.outputs[0]);
                (0..len).map(|i| geom.w[i] * a[i]).sum()
            }
            FormKind::Pointwise => {
                // local[o * nq + q] of each item
                let no = form.outputs.len();
                k.clear();
                k.resize(no * nq, 0.0);
                for (r, &it) in items.iter().enumerate() {
                    for (oi, o) in form.outputs.iter().enumerate() {
                        k[oi * nq..(oi + 1) * nq].copy_from_slice(&reg(o)[r * nq..(r + 1) * nq]);
                    }
                    sink(it, k);
                }
                0.0
            }
        }
    };

    let par = nitems > 1 && crate::parallel_threads() > 1;
    let (nu, nv) = (ubasis.dofs.nbfun, vbasis.dofs.nbfun);
    let vdofs = |it: usize| {
        let e = vbasis.items[it].0;
        &vbasis.dofs.element_dofs[e * nv..(e + 1) * nv]
    };
    let udofs = |it: usize| {
        let e = ubasis.items[it].0;
        &ubasis.dofs.element_dofs[e * nu..(e + 1) * nu]
    };
    let run_items = |items: &[usize], sink: &mut dyn FnMut(usize, &[f64])| {
        let mut sc = Scratch::default();
        for c in items.chunks(CHUNK) {
            work(c, &mut sc, sink);
        }
    };
    let prof = std::env::var("SKFEMX_PROFILE").is_ok();
    Ok(match form.kind {
        FormKind::Bilinear => {
            let t = std::time::Instant::now();
            let part = vbasis.partition.get_or_init(|| Partition::build(vbasis));
            // With `cache` the full pattern (and the entry positions) is kept on
            // the trial basis; otherwise it is rebuilt and entries that only
            // received exact zeros are dropped, as for triplet assembly.
            let key = vbasis as *const Basis as usize;
            let plan = if cache {
                let cached = ubasis.patterns.lock().unwrap().get(&key).cloned();
                cached.unwrap_or_else(|| {
                    let p = Arc::new(Plan::build(ubasis, vbasis, true));
                    ubasis.patterns.lock().unwrap().insert(key, Arc::clone(&p));
                    p
                })
            } else {
                Arc::new(Plan::build(ubasis, vbasis, false))
            };
            if prof {
                eprintln!("  partition + pattern: {:.1} ms ({} blocks, {} colours)", t.elapsed().as_secs_f64() * 1e3, part.interior.len(), part.colors.len());
            }
            let nnz = plan.colidx.len();
            let mut vals = crate::direct::tree::zeros_huge(nnz);
            let mut hit = if cache { vec![] } else { vec![0u8; nnz] };
            let (vp, hp) = (SyncPtr(vals.as_mut_ptr()), SyncPtr(hit.as_mut_ptr()));
            let plan_ref = &*plan;
            let len = nu * nv;
            part.run(par, |items| {
                let mut pos = vec![0usize; len];
                run_items(items, &mut |it, k| {
                    // SAFETY: the partition gives concurrently running jobs
                    // disjoint test DOFs, hence disjoint rows and entries.
                    unsafe {
                        if !plan_ref.map.is_empty() {
                            for (&p, &x) in plan_ref.map[it * len..(it + 1) * len].iter().zip(k) {
                                *vp.get().add(p as usize) += x;
                            }
                            return;
                        }
                        plan_ref.positions(vdofs(it), udofs(it), &mut pos);
                        for (&p, &x) in pos.iter().zip(k) {
                            *vp.get().add(p) += x;
                        }
                        if !cache {
                            for (&p, &x) in pos.iter().zip(k) {
                                if x != 0.0 {
                                    *hp.get().add(p) = 1;
                                }
                            }
                        }
                    }
                });
            });
            let csc = if cache {
                {
                use crate::direct::tree::copy_huge;
                Csr { nrows: plan.nrows, ncols: plan.ncols, rowptr: copy_huge(&plan.rowptr), colidx: copy_huge(&plan.colidx), vals, reuse: true }
            }
            } else {
                let plan = Arc::try_unwrap(plan).unwrap();
                let mut rowptr = plan.rowptr;
                let mut colidx = plan.colidx;
                let mut w = 0;
                let mut s = 0;
                for i in 0..plan.nrows {
                    let e = rowptr[i + 1];
                    for p in s..e {
                        if hit[p] != 0 {
                            colidx[w] = colidx[p];
                            vals[w] = vals[p];
                            w += 1;
                        }
                    }
                    s = e;
                    rowptr[i + 1] = w;
                }
                colidx.truncate(w);
                vals.truncate(w);
                Csr { nrows: plan.nrows, ncols: plan.ncols, rowptr, colidx, vals, reuse: false }
            };
            Assembled::Matrix(csc)
        }
        FormKind::Linear => {
            let part = vbasis.partition.get_or_init(|| Partition::build(vbasis));
            let mut b = vec![0.0; vbasis.dofs.n];
            let bp = SyncPtr(b.as_mut_ptr());
            part.run(par, |items| {
                run_items(items, &mut |it, loc| {
                    // SAFETY: disjoint test DOFs, see above
                    for (&d, &x) in vdofs(it).iter().zip(loc) {
                        unsafe { *bp.get().add(d) += x };
                    }
                });
            });
            Assembled::Vector(b)
        }
        FormKind::Functional => {
            // fixed chunks, summed in order
            let nch = nitems.div_ceil(CHUNK);
            let sums = crate::partition::map_range(nch, par, |c| {
                let items: Vec<usize> = (c * CHUNK..((c + 1) * CHUNK).min(nitems)).collect();
                work(&items, &mut Scratch::default(), &mut |_, _| {})
            });
            Assembled::Scalar(sums.iter().sum())
        }
        FormKind::Pointwise => {
            // every item writes its own points: no reduction, any thread count
            // gives the same values
            let no = form.outputs.len();
            let mut out = vec![0.0; no * nitems * nq];
            let op = SyncPtr(out.as_mut_ptr());
            let nch = nitems.div_ceil(CHUNK);
            crate::partition::map_range(nch, par, |c| {
                let items: Vec<usize> = (c * CHUNK..((c + 1) * CHUNK).min(nitems)).collect();
                work(&items, &mut Scratch::default(), &mut |it, loc| {
                    for oi in 0..no {
                        let dst = (oi * nitems + it) * nq;
                        // SAFETY: the chunks hold disjoint items
                        unsafe { std::ptr::copy_nonoverlapping(loc[oi * nq..].as_ptr(), op.get().add(dst), nq) };
                    }
                });
            });
            Assembled::Points(out)
        }
    })
}

/// Geometry at the quadrature points of a basis, in scikit-fem's layout:
/// `x` and `n`, `t` are `(gdim, nitems, nq)`, `dx` and `h` `(nitems, nq)`.
pub struct QGeometry {
    pub x: Vec<f64>,
    /// integration weights times the measure (scikit-fem's `basis.dx`)
    pub dx: Vec<f64>,
    pub h: Vec<f64>,
    /// facet normals (facet bases) or cell normals (curves in 2D, surfaces in 3D)
    pub n: Option<Vec<f64>>,
    /// unit tangents of curves (cell bases) and of edges (edge bases)
    pub t: Option<Vec<f64>>,
}

pub fn quadrature_geometry(basis: &Basis) -> QGeometry {
    let (gdim, tdim) = (basis.mesh.gdim, basis.mesh.tdim());
    let cell = basis.kind == ItemKind::Cell;
    let needs = Needs {
        cell_normal: cell && gdim == tdim + 1,
        tangent: basis.kind == ItemKind::Edge || (cell && tdim == 1 && gdim > 1),
        ..Default::default()
    };
    let has_n = basis.is_facet() || needs.cell_normal;
    let gtabs = geom_tables(basis, false);
    let (ni, nq) = (basis.items.len(), basis.nq());
    let par = ni > CHUNK && crate::parallel_threads() > 1;
    let chunks = crate::partition::map_range(ni.div_ceil(CHUNK), par, |c| {
        let items: Vec<usize> = (c * CHUNK..((c + 1) * CHUNK).min(ni)).collect();
        let mut g = Geom::default();
        geometry(basis, &items, &gtabs, needs, &mut g);
        g
    });
    let len = ni * nq;
    let mut out = QGeometry {
        x: vec![0.0; gdim * len],
        dx: Vec::with_capacity(len),
        h: Vec::with_capacity(len),
        n: if has_n { Some(vec![0.0; gdim * len]) } else { None },
        t: if needs.tangent { Some(vec![0.0; gdim * len]) } else { None },
    };
    let mut p = 0;
    for g in &chunks {
        out.dx.extend_from_slice(&g.w);
        out.h.extend_from_slice(&g.h);
        for (i, x) in g.x.iter().enumerate() {
            for d in 0..gdim {
                out.x[d * len + p + i] = x[d];
            }
        }
        if let Some(n) = &mut out.n {
            for (i, v) in g.n.iter().enumerate() {
                for d in 0..gdim {
                    n[d * len + p + i] = v[d];
                }
            }
        }
        if let Some(t) = &mut out.t {
            for (i, v) in g.t.iter().enumerate() {
                for d in 0..gdim {
                    t[d * len + p + i] = v[d];
                }
            }
        }
        p += g.w.len();
    }
    out
}

/// A pointwise form reading the value (`what = 0`) or the gradient (`1`) of
/// component `c` of field 0 (`vdim` vector components, `gdim` derivatives):
/// outputs in scikit-fem's order, `(vdim,) (gdim,)` row-major.
pub fn field_tape(c: usize, vdim: usize, vector: bool, gdim: usize, what: usize) -> CompiledForm {
    let mut dag = crate::form::Dag::default();
    let mut raw = vec![];
    let nk = if vector { vdim } else { 1 };
    for k in 0..nk {
        let ds: Vec<u8> = if what == 0 { vec![0] } else { (1..=gdim as u8).collect() };
        for d in ds {
            let id = dag.term(Term::Field { f: 0, c: c as u16, k: k as u8, d });
            raw.push((None, None, id));
        }
    }
    crate::form::build_tape(&dag, raw, FormKind::Pointwise)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::form::{compile, TNode};
    use crate::refcell::CellType;

    fn node(op: &str, args: Vec<usize>, ints: Vec<i64>, shape: Vec<usize>) -> TNode {
        TNode { op: op.into(), args, ints, floats: vec![], shape }
    }

    /// A P1 vector element stored with dense component tables (the general
    /// path that Raviart-Thomas and Nedelec elements will take) gives
    /// exactly the matrices of ElementVector(P1).
    #[test]
    fn dense_component_tables_match_vector_element() {
        for (cell, spec, dim) in [(CellType::Tri, "TriP1", 2), (CellType::Quad, "QuadQ2", 2), (CellType::Tet, "TetP2", 3)] {
            let p: Vec<f64> = cell.vertices().iter().flat_map(|v| v[..dim].iter().map(|x| x * 1.3 + 0.1 * x * x)).collect();
            let mut m = Mesh::new(cell, dim, p, (0..cell.nverts()).collect()).unwrap();
            for _ in 0..2 {
                m = m.refined();
            }
            let m = Arc::new(m);
            // sum(grad u * grad v) + (1 + x0) sum(u * v) + div u div v
            let d = dim;
            let nodes = vec![
                node("trial", vec![], vec![0, 1], vec![d, d]),
                node("test", vec![], vec![0, 1], vec![d, d]),
                node("mul", vec![0, 1], vec![], vec![d, d]),
                node("sum", vec![2], vec![], vec![]),
                node("trial", vec![], vec![0, 0], vec![d]),
                node("test", vec![], vec![0, 0], vec![d]),
                node("mul", vec![4, 5], vec![], vec![d]),
                node("sum", vec![6], vec![], vec![]),
                node("x", vec![], vec![], vec![d]),
                node("gather", vec![8], vec![0], vec![]),
                node("mul", vec![9, 7], vec![], vec![]),
                node("add", vec![3, 10], vec![], vec![]),
                node("gather", vec![0], (0..d).map(|i| (i * d + i) as i64).collect(), vec![d]),
                node("sum", vec![12], vec![], vec![]),
                node("gather", vec![1], (0..d).map(|i| (i * d + i) as i64).collect(), vec![d]),
                node("sum", vec![14], vec![], vec![]),
                node("mul", vec![13, 15], vec![], vec![]),
                node("add", vec![11, 16], vec![], vec![]),
            ];
            let form = compile(&nodes, 17, FormKind::Bilinear).unwrap();
            let lnodes = vec![node("test", vec![], vec![0, 1], vec![d, d]), node("sum", vec![0], vec![], vec![])];
            let lform = compile(&lnodes, 1, FormKind::Linear).unwrap();
            let run = |s: &str| {
                let b = Basis::new(Arc::clone(&m), Arc::new(Element::parse(s).unwrap()), None, None).unwrap();
                let a = match assemble(&form, &b, &b, &[], false).unwrap() {
                    Assembled::Matrix(c) => c,
                    _ => unreachable!(),
                };
                let f = match assemble(&lform, &b, &b, &[], false).unwrap() {
                    Assembled::Vector(v) => v,
                    _ => unreachable!(),
                };
                (a, f)
            };
            let (a, f) = run(&format!("vector({spec})"));
            let (b, g) = run(&format!("densevector({spec})"));
            assert_eq!(a.rowptr, b.rowptr, "{spec}");
            assert_eq!(a.colidx, b.colidx);
            assert!(a.vals.iter().zip(&b.vals).all(|(x, y)| x.to_bits() == y.to_bits()), "{spec}");
            assert!(f.iter().zip(&g).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }
}
