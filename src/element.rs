//! Lagrange elements (P0, P1/P2 on lines and simplices, Q1/Q2 on quads and
//! hexes), plus ElementVector and ElementComposite built on top of them.
//!
//! Every element component declares how its reference basis is pushed
//! forward to the physical cell ([`MapKind`], see
//! [`crate::geometry::push_forward`]), whether its functions are nonzero in
//! one vector component each ([`Sparsity`]) and how the DOFs of an entity are
//! reordered between neighbours ([`DofPerm`]). All Lagrange elements use the
//! identity map, are component-sparse and need no reordering.

use crate::refcell::CellType;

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

/// Reordering of the DOFs of an edge or facet between neighbouring
/// elements, driven by the orientation codes of
/// [`crate::mesh::Mesh::orientations`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DofPerm {
    /// one DOF per entity or symmetric DOFs (all Lagrange elements here)
    Identity,
    /// several DOFs along a 2-vertex entity (edges, facets of 2D cells),
    /// numbered from the local first vertex: reversed on entities whose
    /// global direction (lower to higher vertex index) is opposite to the
    /// local one, as P3 Lagrange or second-kind Nedelec edges need
    ReverseOnReversedEdges,
}

/// A scalar Lagrange element.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalarElement {
    pub cell: CellType,
    pub degree: usize,
    /// number of dofs per entity of kind [vertex, edge, facet, interior]
    pub counts: [usize; 4],
    /// local dofs in skfem order: (kind, local entity)
    pub dofs: Vec<(usize, usize)>,
    /// reference coordinates of nodes
    pub nodes: Vec<[f64; 3]>,
    /// for simplex P2 nodes: pair of barycentric indices (a, b) (a == b for vertices)
    bary: Vec<(usize, usize)>,
    pub map: MapKind,
}

impl ScalarElement {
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
        Ok(ScalarElement { cell, degree, counts, dofs, nodes, bary, map: MapKind::Identity })
    }

    pub fn nbfun(&self) -> usize {
        self.dofs.len()
    }

    /// Values and reference gradients of all basis functions at `xi`.
    pub fn eval(&self, xi: &[f64; 3], vals: &mut [f64], grads: &mut [[f64; 3]]) {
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
    /// `true` for ElementVector
    pub vector: bool,
    /// number of vector components (1 for scalar components)
    pub vdim: usize,
    pub sparsity: Sparsity,
}

impl Component {
    pub fn map(&self) -> MapKind {
        self.scalar.map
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

#[derive(Clone, Debug)]
pub struct Element {
    pub cell: CellType,
    pub comps: Vec<Component>,
    pub composite: bool,
    pub counts: [usize; 4],
    pub local: Vec<LocalDof>,
    pub spec: String,
    pub perm: DofPerm,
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
            let (cell, degree) = match name.as_str() {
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
                _ => return Err(format!("unknown element '{name}'")),
            };
            let scalar = ScalarElement::new(cell, degree)?;
            let vdim = if vector { vdim.unwrap_or(cell.dim()) } else { 1 };
            comps.push(Component { scalar, vector, vdim, sparsity });
        }
        let cell = comps[0].scalar.cell;
        if comps.iter().any(|c| c.scalar.cell != cell) {
            return Err("all components of ElementComposite must share the cell type".into());
        }
        let ncomp = comps.len();
        // counts per entity
        let mut counts = [0usize; 4];
        for kind in 0..4 {
            counts[kind] = comps.iter().map(|c| c.scalar.counts[kind] * c.vdim).sum();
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
                        for k in 0..c.vdim {
                            let mut name = "u".to_string();
                            if c.vector {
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
        Ok(Element { cell, comps, composite, counts, local, spec, perm: DofPerm::Identity })
    }

    pub fn nbfun(&self) -> usize {
        self.local.len()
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
