//! Lagrange elements (P1/P2 on simplices, Q1/Q2 on quads/hexes), plus
//! ElementVector and ElementComposite built on top of them.

use crate::refcell::CellType;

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
}

impl ScalarElement {
    pub fn new(cell: CellType, degree: usize) -> Result<Self, String> {
        if degree != 1 && degree != 2 {
            return Err(format!("unsupported degree {degree}"));
        }
        let counts = match (cell, degree) {
            (_, 1) => [1, 0, 0, 0],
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
        Ok(ScalarElement { cell, degree, counts, dofs, nodes, bary })
    }

    pub fn nbfun(&self) -> usize {
        self.dofs.len()
    }

    /// Values and reference gradients of all basis functions at `xi`.
    pub fn eval(&self, xi: &[f64; 3], vals: &mut [f64], grads: &mut [[f64; 3]]) {
        let dim = self.cell.dim();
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
    pub vdim: usize,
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
            let (vector, name) = if let Some(n) = p.strip_prefix("vector(").and_then(|s| s.strip_suffix(')')) {
                (true, n.to_string())
            } else {
                (false, p.clone())
            };
            let (cell, degree) = match name.as_str() {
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
            let vdim = if vector { cell.dim() } else { 1 };
            comps.push(Component { scalar, vector, vdim });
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
        Ok(Element { cell, comps, composite, counts, local, spec })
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
