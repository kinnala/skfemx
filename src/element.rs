//! Scalar elements, plus ElementVector, ElementComposite and ElementDG built
//! on top of them.
//!
//! The Lagrange elements P0, P1/P2 on lines and simplices and Q0-Q2 on quads
//! and hexes are evaluated in closed form (their matrices are unchanged by
//! the generic definitions); every other scalar element is an
//! [`ElemDef`] (high-order Lagrange, Mini, Crouzeix-Raviart, bubbles).
//!
//! Every element component declares how its reference basis is pushed
//! forward to the physical cell ([`MapKind`], see
//! [`crate::geometry::push_forward`]) and whether its functions are nonzero
//! in one vector component each ([`Sparsity`]). The DOFs of edges and facets
//! whose basis depends on the order of the entity's vertices are oriented by
//! the entity transformations of the definition ([`LocalTransform`]), applied
//! per element to element matrices, vectors and interpolation coefficients.

use crate::elemdef::ElemDef;
use crate::vecdef::VecDef;
use crate::mesh::Mesh;
use crate::refcell::CellType;
use std::sync::Arc;

/// How reference basis functions become physical ones; see
/// [`crate::geometry::push_forward`] for the formulas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapKind {
    /// H1: values unchanged, gradients by the (pseudo-)inverse Jacobian
    Identity,
    /// H(div): Raviart-Thomas, BDM
    ContravariantPiola,
    /// H(curl): Nedelec
    CovariantPiola,
    /// H(div div): Hellan-Herrmann-Johnson
    DoubleContravariantPiola,
    /// a per-element matrix from J and facet normals/tangents (Hermite,
    /// Morley, Argyris; Kirby's general transformation)
    ElementTransform,
}

/// Which vector components the basis functions of an element component
/// are nonzero in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sparsity {
    /// every basis function is nonzero in one component only, and all
    /// components share one scalar table (ElementVector, scalar elements):
    /// the assembly works per (test component, trial component) pair
    PerComponent,
    /// every basis function may be nonzero in every component (RT, Nedelec):
    /// one table per component over all functions
    Dense,
}

/// A scalar element.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalarElement {
    pub cell: CellType,
    /// the degree of the closed-form Lagrange elements (unused with `def`)
    pub degree: usize,
    /// scikit-fem's `maxdeg`: the default integration order is twice this
    pub maxdeg: usize,
    /// number of dofs per entity of kind [vertex, edge, facet, interior]
    pub counts: [usize; 4],
    /// local dofs in skfem order: (kind, local entity)
    pub dofs: Vec<(usize, usize)>,
    /// reference coordinates of nodes (NaN for DOFs that are not point values)
    pub nodes: Vec<[f64; 3]>,
    /// scikit-fem's DOF name of each basis function
    pub names: Vec<String>,
    /// for simplex P2 nodes: pair of barycentric indices (a, b) (a == b for vertices)
    bary: Vec<(usize, usize)>,
    pub map: MapKind,
    /// the generic definition (`None`: closed-form Lagrange)
    pub def: Option<Arc<ElemDef>>,
    /// ElementDG: all DOFs are interior DOFs and the entity
    /// transformations are not applied
    pub dg: bool,
    /// the vector-valued (Piola-mapped) definition of H(div)/H(curl)
    /// elements
    pub vdef: Option<Arc<VecDef>>,
    /// the number of components of the values (1 for scalar elements)
    pub value_dim: usize,
}

impl ScalarElement {
    /// The scalar element of a spec: the closed-form Lagrange names (`TriP1`,
    /// `QuadQ2`, ...), the generic families of [`ElemDef::from_spec`] and
    /// `DG(E)`.
    pub fn from_spec(name: &str) -> Result<Self, String> {
        if let Some(inner) = name.strip_prefix("DG(").and_then(|s| s.strip_suffix(')')) {
            let mut e = ScalarElement::from_spec(inner)?;
            if e.dg {
                return Err("ElementDG of ElementDG".into());
            }
            let nb = e.nbfun();
            // scikit-fem's names: those of the original DOFs, entity by entity
            e.dofs = vec![(3, 0); nb];
            e.counts = [0, 0, 0, nb];
            e.dg = true;
            return Ok(e);
        }
        let (cell, degree) = match name {
            "LineP0" => (CellType::Line, 0),
            "LineP1" => (CellType::Line, 1),
            "LineP2" => (CellType::Line, 2),
            "TriP0" => (CellType::Tri, 0),
            "QuadQ0" | "Quad0" => (CellType::Quad, 0),
            "TetP0" => (CellType::Tet, 0),
            "HexQ0" | "Hex0" => (CellType::Hex, 0),
            "TriP1" => (CellType::Tri, 1),
            "TriP2" => (CellType::Tri, 2),
            "QuadQ1" | "Quad1" => (CellType::Quad, 1),
            "QuadQ2" | "Quad2" => (CellType::Quad, 2),
            "TetP1" => (CellType::Tet, 1),
            "TetP2" => (CellType::Tet, 2),
            "HexQ1" | "Hex1" => (CellType::Hex, 1),
            "HexQ2" | "Hex2" => (CellType::Hex, 2),
            _ => {
                if let Some(d) = ElemDef::from_spec(name) {
                    return Ok(ScalarElement::from_def(d?));
                }
                if let Some(d) = VecDef::from_spec(name) {
                    return Ok(ScalarElement::from_vdef(d?));
                }
                return Err(format!("unknown element '{name}'"));
            }
        };
        ScalarElement::new(cell, degree)
    }

    pub fn from_def(def: ElemDef) -> Self {
        ScalarElement {
            cell: def.cell,
            degree: def.pdeg,
            maxdeg: def.maxdeg,
            counts: def.counts,
            dofs: def.dofs.clone(),
            nodes: def.nodes.clone(),
            names: def.names.clone(),
            bary: vec![],
            map: MapKind::Identity,
            def: Some(Arc::new(def)),
            dg: false,
            vdef: None,
            value_dim: 1,
        }
    }

    pub fn from_vdef(def: VecDef) -> Self {
        ScalarElement {
            cell: def.cell,
            degree: def.pdeg,
            maxdeg: def.maxdeg,
            counts: def.counts,
            dofs: def.dofs.clone(),
            nodes: def.nodes.clone(),
            names: def.names.clone(),
            bary: vec![],
            map: def.map,
            def: None,
            dg: false,
            value_dim: def.vdim,
            vdef: Some(Arc::new(def)),
        }
    }

    /// Values and reference Jacobians of a vector-valued element at many
    /// points: `vals[(q * nbfun + i) * value_dim + c]`.
    pub fn tabulate_vec(&self, points: &[[f64; 3]], vals: &mut [f64], jac: &mut [[f64; 3]]) {
        self.vdef.as_ref().expect("a vector-valued element").tabulate(points, vals, jac)
    }

    pub fn new(cell: CellType, degree: usize) -> Result<Self, String> {
        if degree > 2 {
            return Err(format!("unsupported degree {degree}"));
        }
        let counts = match (cell, degree) {
            (_, 0) => [0, 0, 0, 1],
            (_, 1) => [1, 0, 0, 0],
            (CellType::Line, 2) => [1, 0, 0, 1],
            (CellType::Tri, 2) => [1, 0, 1, 0],
            (CellType::Tet, 2) => [1, 1, 0, 0],
            (CellType::Quad, 2) => [1, 0, 1, 1],
            (CellType::Hex, 2) => [1, 1, 1, 1],
            _ => unreachable!(),
        };
        let mut dofs = vec![];
        let mut nodes = vec![];
        let mut bary = vec![];
        for kind in 0..4 {
            if counts[kind] == 0 {
                continue;
            }
            for ent in 0..cell.nentities(kind) {
                dofs.push((kind, ent));
                nodes.push(cell.entity_centroid(kind, ent));
                let vs = cell.entity_vertices(kind, ent);
                bary.push(if vs.len() >= 2 { (vs[0], vs[1]) } else { (vs[0], vs[0]) });
            }
        }
        let n = dofs.len();
        let maxdeg = if cell.is_simplex() { degree } else { degree * cell.dim() };
        Ok(ScalarElement { cell, degree, maxdeg, counts, dofs, nodes, names: vec!["u".into(); n], bary, map: MapKind::Identity, def: None, dg: false, vdef: None, value_dim: 1 })
    }

    pub fn nbfun(&self) -> usize {
        self.dofs.len()
    }

    /// The entity transformations of the element (none for DG).
    pub fn transforms(&self) -> &[crate::elemdef::EntityTransform] {
        if self.dg {
            return &[];
        }
        match (&self.def, &self.vdef) {
            (Some(d), _) => &d.transforms,
            (_, Some(v)) => &v.transforms,
            _ => &[],
        }
    }

    /// Values and reference gradients at many points: `vals[q * nbfun + i]`.
    pub fn tabulate(&self, points: &[[f64; 3]], vals: &mut [f64], grads: &mut [[f64; 3]]) {
        if let Some(d) = &self.def {
            return d.tabulate(points, vals, grads);
        }
        let ns = self.nbfun();
        for (q, x) in points.iter().enumerate() {
            self.eval(x, &mut vals[q * ns..(q + 1) * ns], &mut grads[q * ns..(q + 1) * ns]);
        }
    }

    /// Values and reference gradients of all basis functions at `xi`.
    pub fn eval(&self, xi: &[f64; 3], vals: &mut [f64], grads: &mut [[f64; 3]]) {
        if let Some(d) = &self.def {
            return d.eval(xi, vals, grads);
        }
        let dim = self.cell.dim();
        if self.degree == 0 {
            vals[0] = 1.0;
            grads[0] = [0.0; 3];
            return;
        }
        if self.cell.is_simplex() {
            let nv = self.cell.nverts();
            let mut lam = [0.0; 4];
            let mut dlam = [[0.0; 3]; 4];
            lam[0] = 1.0 - (0..dim).map(|d| xi[d]).sum::<f64>();
            for d in 0..dim {
                dlam[0][d] = -1.0;
                lam[d + 1] = xi[d];
                dlam[d + 1][d] = 1.0;
            }
            if self.degree == 1 {
                for i in 0..nv {
                    vals[i] = lam[i];
                    grads[i] = dlam[i];
                }
            } else {
                for (i, &(a, b)) in self.bary.iter().enumerate() {
                    if a == b {
                        vals[i] = lam[a] * (2.0 * lam[a] - 1.0);
                        let f = 4.0 * lam[a] - 1.0;
                        grads[i] = [f * dlam[a][0], f * dlam[a][1], f * dlam[a][2]];
                    } else {
                        vals[i] = 4.0 * lam[a] * lam[b];
                        let mut g = [0.0; 3];
                        for d in 0..3 {
                            g[d] = 4.0 * (dlam[a][d] * lam[b] + lam[a] * dlam[b][d]);
                        }
                        grads[i] = g;
                    }
                }
            }
        } else {
            // tensor-product Lagrange: product of 1D polynomials at node coords
            for (i, node) in self.nodes.iter().enumerate() {
                let mut f = [1.0; 3];
                let mut df = [0.0; 3];
                for d in 0..dim {
                    let (v, dv) = lagrange_1d(self.degree, node[d], xi[d]);
                    f[d] = v;
                    df[d] = dv;
                }
                let mut val = 1.0;
                for d in 0..dim {
                    val *= f[d];
                }
                vals[i] = val;
                let mut g = [0.0; 3];
                for d in 0..dim {
                    let mut gd = df[d];
                    for e in 0..dim {
                        if e != d {
                            gd *= f[e];
                        }
                    }
                    g[d] = gd;
                }
                grads[i] = g;
            }
        }
    }
}

impl ScalarElement {
    /// Reference second derivatives `hess[i][a][b]` of all basis functions
    /// at `xi` (geometry maps of curved cells, Hessians on non-affine cells).
    pub fn eval_hess(&self, xi: &[f64; 3], hess: &mut [[[f64; 3]; 3]]) {
        if let Some(d) = &self.def {
            return d.eval_hess(xi, hess);
        }
        let dim = self.cell.dim();
        for h in hess.iter_mut().take(self.nbfun()) {
            *h = [[0.0; 3]; 3];
        }
        if self.degree == 0 {
            return;
        }
        if self.cell.is_simplex() {
            if self.degree == 1 {
                return;
            }
            let mut dlam = [[0.0; 3]; 4];
            for d in 0..dim {
                dlam[0][d] = -1.0;
                dlam[d + 1][d] = 1.0;
            }
            for (i, &(a, b)) in self.bary.iter().enumerate() {
                for p in 0..3 {
                    for q in 0..3 {
                        // lambda_a (2 lambda_a - 1): 4 dl_a dl_a^T; 4 lambda_a lambda_b: 4 (dl_a dl_b^T + dl_b dl_a^T)
                        hess[i][p][q] = if a == b {
                            4.0 * dlam[a][p] * dlam[a][q]
                        } else {
                            4.0 * (dlam[a][p] * dlam[b][q] + dlam[b][p] * dlam[a][q])
                        };
                    }
                }
            }
            return;
        }
        for (i, node) in self.nodes.iter().enumerate() {
            let mut f = [1.0; 3];
            let mut df = [0.0; 3];
            let mut d2f = [0.0; 3];
            for d in 0..dim {
                let (v, dv) = lagrange_1d(self.degree, node[d], xi[d]);
                f[d] = v;
                df[d] = dv;
                d2f[d] = lagrange_1d_dd(self.degree, node[d]);
            }
            for p in 0..dim {
                for q in 0..dim {
                    let mut h = 1.0;
                    for d in 0..dim {
                        h *= if p == q && d == p {
                            d2f[d]
                        } else if d == p || d == q {
                            df[d]
                        } else {
                            f[d]
                        };
                    }
                    hess[i][p][q] = h;
                }
            }
        }
    }
}

/// Second derivative of `lagrange_1d` (constant).
fn lagrange_1d_dd(degree: usize, c: f64) -> f64 {
    if degree == 1 {
        0.0
    } else if !(0.25..=0.75).contains(&c) {
        4.0
    } else {
        -8.0
    }
}

/// 1D Lagrange polynomial on nodes {0,1} (degree 1) or {0,1/2,1} (degree 2)
/// associated with node `c`, evaluated at x: (value, derivative).
fn lagrange_1d(degree: usize, c: f64, x: f64) -> (f64, f64) {
    if degree == 1 {
        if c > 0.5 {
            (x, 1.0)
        } else {
            (1.0 - x, -1.0)
        }
    } else if c < 0.25 {
        // 2 (x - 1/2)(x - 1)
        (2.0 * (x - 0.5) * (x - 1.0), 4.0 * x - 3.0)
    } else if c > 0.75 {
        // 2 x (x - 1/2)
        (2.0 * x * (x - 0.5), 4.0 * x - 1.0)
    } else {
        (4.0 * x * (1.0 - x), 4.0 - 8.0 * x)
    }
}

/// A component of a (possibly composite) element: scalar or vector-valued.
#[derive(Clone, Debug, PartialEq)]
pub struct Component {
    pub scalar: ScalarElement,
    /// `true` for ElementVector and the vector-valued (Piola) elements
    pub vector: bool,
    /// number of vector components (1 for scalar components)
    pub vdim: usize,
    pub sparsity: Sparsity,
    /// a vector-valued element mapped by a Piola transformation: one set
    /// of DOFs whose basis functions are nonzero in every component
    pub piola: bool,
}

impl Component {
    pub fn map(&self) -> MapKind {
        self.scalar.map
    }

    /// The copies of the scalar DOFs: `vdim` for ElementVector, 1 otherwise.
    pub fn copies(&self) -> usize {
        if self.piola {
            1
        } else {
            self.vdim
        }
    }
}

/// A local dof of a (possibly composite) element.
#[derive(Clone, Debug)]
pub struct LocalDof {
    pub comp: usize,
    /// vector component index (0 for scalar components)
    pub k: usize,
    /// index of the scalar basis function
    pub s: usize,
    pub kind: usize,
    pub ent: usize,
    /// position among the dofs of this kind attached to one entity
    pub slot: usize,
    pub name: String,
}

/// The transformations of the DOFs of one entity, in the local numbering
/// of the (vector, composite) element: on an element where the entity has
/// orientation code `c`, the basis functions `ix` become `phi'_j = sum_m
/// mats[c][j][m] phi_{ix[m]}` (see [`crate::elemdef`]).
#[derive(Clone, Debug)]
pub struct LocalTransform {
    pub kind: usize,
    pub ent: usize,
    pub ix: Vec<usize>,
    pub mats: Arc<Vec<Option<Vec<f64>>>>,
}

#[derive(Clone, Debug)]
pub struct Element {
    pub cell: CellType,
    pub comps: Vec<Component>,
    pub composite: bool,
    pub counts: [usize; 4],
    pub local: Vec<LocalDof>,
    pub spec: String,
    /// the entity transformations (empty for most elements)
    pub transforms: Vec<LocalTransform>,
}

impl Element {
    /// Parse specs like `TriP1`, `vector(HexQ2)`, `composite(vector(TriP2),TriP1)`.
    pub fn parse(spec: &str) -> Result<Element, String> {
        let spec = spec.replace(' ', "");
        let (composite, parts): (bool, Vec<String>) =
            if let Some(inner) = spec.strip_prefix("composite(").and_then(|s| s.strip_suffix(')')) {
                (true, split_top(inner))
            } else {
                (false, vec![spec.clone()])
            };
        let mut comps = vec![];
        for p in &parts {
            #[allow(unused_mut)]
            let mut sparsity = Sparsity::PerComponent;
            // test-only: a vector element stored with dense component tables
            #[cfg(test)]
            let p = &match p.strip_prefix("dense") {
                Some(rest) if rest.starts_with("vector(") => {
                    sparsity = Sparsity::Dense;
                    rest.to_string()
                }
                _ => p.clone(),
            };
            // vector(E) or vector(E,n): n components (default: the cell dimension)
            let (vector, name, vdim) = if let Some(n) = p.strip_prefix("vector(").and_then(|s| s.strip_suffix(')')) {
                let args = split_top(n);
                let vdim = match args.get(1) {
                    None => None,
                    Some(k) => match k.parse::<usize>() {
                        Ok(k) if (1..=3).contains(&k) => Some(k),
                        _ => return Err(format!("vector dimension must be 1, 2 or 3, got '{k}'")),
                    },
                };
                if args.len() > 2 {
                    return Err(format!("invalid element spec '{p}'"));
                }
                (true, args[0].clone(), vdim)
            } else {
                (false, p.clone(), None)
            };
            let scalar = ScalarElement::from_spec(&name)?;
            let cell = scalar.cell;
            if scalar.vdef.is_some() {
                if vector || scalar.dg {
                    return Err(format!("'{name}' is vector-valued: ElementVector and ElementDG take scalar elements"));
                }
                let vdim = scalar.value_dim;
                comps.push(Component { scalar, vector: true, vdim, sparsity: Sparsity::Dense, piola: true });
                continue;
            }
            let vdim = if vector { vdim.unwrap_or(cell.dim()) } else { 1 };
            comps.push(Component { scalar, vector, vdim, sparsity, piola: false });
        }
        let cell = comps[0].scalar.cell;
        if comps.iter().any(|c| c.scalar.cell != cell) {
            return Err("all components of ElementComposite must share the cell type".into());
        }
        let ncomp = comps.len();
        // counts per entity
        let mut counts = [0usize; 4];
        for kind in 0..4 {
            counts[kind] = comps.iter().map(|c| c.scalar.counts[kind] * c.copies()).sum();
        }
        // local dofs
        let mut local = vec![];
        for kind in 0..4 {
            for ent in 0..cell.nentities(kind) {
                let mut slot = 0;
                for (ci, c) in comps.iter().enumerate() {
                    for (s, &(sk, se)) in c.scalar.dofs.iter().enumerate() {
                        if sk != kind || se != ent {
                            continue;
                        }
                        for k in 0..c.copies() {
                            let mut name = c.scalar.names[s].clone();
                            if c.vector && !c.piola {
                                name = format!("{name}^{}", k + 1);
                            }
                            if composite {
                                name = format!("{name}^{}", ci + 1);
                            }
                            local.push(LocalDof { comp: ci, k, s, kind, ent, slot, name });
                            slot += 1;
                        }
                    }
                }
            }
        }
        let _ = ncomp;
        // the transformations of each component and vector component
        let mut transforms = vec![];
        for (ci, c) in comps.iter().enumerate() {
            for t in c.scalar.transforms() {
                let mats = Arc::new(t.mats.clone());
                for k in 0..c.copies() {
                    let ix = t
                        .ix
                        .iter()
                        .map(|&s| local.iter().position(|ld| ld.comp == ci && ld.k == k && ld.s == s).unwrap())
                        .collect();
                    transforms.push(LocalTransform { kind: t.kind, ent: t.ent, ix, mats: Arc::clone(&mats) });
                }
            }
        }
        Ok(Element { cell, comps, composite, counts, local, spec, transforms })
    }

    pub fn nbfun(&self) -> usize {
        self.local.len()
    }

    /// Calls `f(ix, T)` for every entity of element `e` of `mesh` whose
    /// basis functions are transformed (`T` row-major, `ix.len()` square).
    pub fn for_each_transform(&self, mesh: &Mesh, e: usize, mut f: impl FnMut(&[usize], &[f64])) {
        if self.transforms.is_empty() {
            return;
        }
        let ori = mesh.orientations();
        let (nec, nfc) = (self.cell.nedges(), self.cell.nfacets());
        for t in &self.transforms {
            let code = match t.kind {
                1 => ori.t2e[e * nec + t.ent],
                2 => ori.t2f[e * nfc + t.ent],
                _ => 0,
            } as usize;
            if let Some(m) = &t.mats[code] {
                f(&t.ix, m);
            }
        }
    }

    /// Transform the rows (local DOFs) of `data` (`nbfun x ncols`) on
    /// element `e`: row j becomes `sum_m T[j][m] row ix[m]`. Applied to the
    /// test side of element matrices, to element vectors and to tabulated
    /// basis values.
    pub fn transform_rows(&self, mesh: &Mesh, e: usize, data: &mut [f64], ncols: usize) {
        self.for_each_transform(mesh, e, |ix, t| {
            let n = ix.len();
            if n == 1 {
                // a sign: the same products as below (0 + c * x)
                for x in &mut data[ix[0] * ncols..(ix[0] + 1) * ncols] {
                    *x *= t[0];
                }
                return;
            }
            // the old rows, on the stack for small blocks
            let mut stack = [0.0f64; 256];
            let mut heap = vec![];
            let old: &mut [f64] = if n * ncols <= stack.len() {
                &mut stack[..n * ncols]
            } else {
                heap.resize(n * ncols, 0.0);
                &mut heap
            };
            for (m, &i) in ix.iter().enumerate() {
                old[m * ncols..(m + 1) * ncols].copy_from_slice(&data[i * ncols..(i + 1) * ncols]);
            }
            for (j, &ij) in ix.iter().enumerate() {
                let row = &mut data[ij * ncols..(ij + 1) * ncols];
                row.fill(0.0);
                for m in 0..n {
                    let c = t[j * n + m];
                    if c != 0.0 {
                        for (r, o) in row.iter_mut().zip(&old[m * ncols..(m + 1) * ncols]) {
                            *r += c * o;
                        }
                    }
                }
            }
        });
    }

    /// Transform the columns (local DOFs) of `data` (`nrows x nbfun`) on
    /// element `e`: the trial side of element matrices.
    pub fn transform_cols(&self, mesh: &Mesh, e: usize, data: &mut [f64], nrows: usize) {
        let nb = self.nbfun();
        self.for_each_transform(mesh, e, |ix, t| {
            let n = ix.len();
            let mut stack = [0.0f64; 64];
            let mut heap = vec![];
            let old: &mut [f64] = if n <= stack.len() {
                &mut stack[..n]
            } else {
                heap.resize(n, 0.0);
                &mut heap
            };
            for r in 0..nrows {
                let row = &mut data[r * nb..(r + 1) * nb];
                for (m, &im) in ix.iter().enumerate() {
                    old[m] = row[im];
                }
                for (j, &ij) in ix.iter().enumerate() {
                    row[ij] = (0..n).map(|m| t[j * n + m] * old[m]).sum();
                }
            }
        });
    }

    /// Transform DOF values gathered on element `e` into the coefficients of
    /// the untransformed basis functions: `c[ix[m]] = sum_j T[j][m] c[ix[j]]`.
    pub fn transform_coefs(&self, mesh: &Mesh, e: usize, c: &mut [f64]) {
        self.for_each_transform(mesh, e, |ix, t| {
            let n = ix.len();
            let mut stack = [0.0f64; 64];
            let mut heap = vec![];
            let old: &mut [f64] = if n <= stack.len() {
                &mut stack[..n]
            } else {
                heap.resize(n, 0.0);
                &mut heap
            };
            for (o, &i) in old.iter_mut().zip(ix) {
                *o = c[i];
            }
            for (m, &im) in ix.iter().enumerate() {
                c[im] = (0..n).map(|j| t[j * n + m] * old[j]).sum();
            }
        });
    }

    /// The element of a single component, as a standalone element.
    pub fn component_spec(&self, c: usize) -> String {
        if !self.composite {
            return self.spec.clone();
        }
        let parts = split_top(
            self.spec
                .strip_prefix("composite(")
                .and_then(|s| s.strip_suffix(')'))
                .unwrap(),
        );
        parts[c].clone()
    }
}

fn split_top(s: &str) -> Vec<String> {
    let mut out = vec![];
    let mut depth = 0;
    let mut cur = String::new();
    for ch in s.chars() {
        match ch {
            '(' => {
                depth += 1;
                cur.push(ch)
            }
            ')' => {
                depth -= 1;
                cur.push(ch)
            }
            ',' if depth == 0 => out.push(std::mem::take(&mut cur)),
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}
