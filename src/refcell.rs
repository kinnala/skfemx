//! Reference cells. Vertex, edge and facet orderings follow scikit-fem exactly,
//! so that mesh arrays (p, t) and dof locations are interchangeable.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CellType {
    Line,
    Tri,
    Quad,
    Tet,
    Hex,
}

/// Reference domain of a facet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FacetType {
    /// a vertex (facets of line cells): one point of weight 1
    Point,
    Line,
    Tri,
    Quad,
}

const LINE_V: [[f64; 3]; 2] = [[0., 0., 0.], [1., 0., 0.]];
const TRI_V: [[f64; 3]; 3] = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
const QUAD_V: [[f64; 3]; 4] = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
const TET_V: [[f64; 3]; 4] = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
const HEX_V: [[f64; 3]; 8] = [
    [1., 1., 1.],
    [1., 1., 0.],
    [1., 0., 1.],
    [0., 1., 1.],
    [1., 0., 0.],
    [0., 1., 0.],
    [0., 0., 1.],
    [0., 0., 0.],
];

const LINE_F: [&[usize]; 2] = [&[0], &[1]];
const TRI_F: [&[usize]; 3] = [&[0, 1], &[1, 2], &[0, 2]];
const QUAD_F: [&[usize]; 4] = [&[0, 1], &[1, 2], &[2, 3], &[0, 3]];
const TET_F: [&[usize]; 4] = [&[0, 1, 2], &[0, 1, 3], &[0, 2, 3], &[1, 2, 3]];
const HEX_F: [&[usize]; 6] = [
    &[0, 1, 4, 2],
    &[0, 2, 6, 3],
    &[0, 3, 5, 1],
    &[2, 4, 7, 6],
    &[1, 5, 7, 4],
    &[3, 6, 7, 5],
];
const TET_E: [[usize; 2]; 6] = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];
const HEX_E: [[usize; 2]; 12] = [
    [0, 1],
    [0, 2],
    [0, 3],
    [1, 4],
    [1, 5],
    [2, 4],
    [2, 6],
    [3, 5],
    [3, 6],
    [4, 7],
    [5, 7],
    [6, 7],
];

impl CellType {
    pub fn from_str(s: &str) -> Option<CellType> {
        match s {
            "line" => Some(CellType::Line),
            "tri" => Some(CellType::Tri),
            "quad" => Some(CellType::Quad),
            "tet" => Some(CellType::Tet),
            "hex" => Some(CellType::Hex),
            _ => None,
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            CellType::Line => "line",
            CellType::Tri => "tri",
            CellType::Quad => "quad",
            CellType::Tet => "tet",
            CellType::Hex => "hex",
        }
    }
    /// Topological dimension of the cell.
    pub fn dim(&self) -> usize {
        match self {
            CellType::Line => 1,
            CellType::Tri | CellType::Quad => 2,
            _ => 3,
        }
    }
    pub fn is_simplex(&self) -> bool {
        matches!(self, CellType::Line | CellType::Tri | CellType::Tet)
    }
    pub fn vertices(&self) -> &'static [[f64; 3]] {
        match self {
            CellType::Line => &LINE_V,
            CellType::Tri => &TRI_V,
            CellType::Quad => &QUAD_V,
            CellType::Tet => &TET_V,
            CellType::Hex => &HEX_V,
        }
    }
    pub fn nverts(&self) -> usize {
        self.vertices().len()
    }
    pub fn facets(&self) -> &'static [&'static [usize]] {
        match self {
            CellType::Line => &LINE_F,
            CellType::Tri => &TRI_F,
            CellType::Quad => &QUAD_F,
            CellType::Tet => &TET_F,
            CellType::Hex => &HEX_F,
        }
    }
    pub fn nfacets(&self) -> usize {
        self.facets().len()
    }
    /// Edges (only meaningful as a separate entity in 3D).
    pub fn edges(&self) -> &'static [[usize; 2]] {
        match self {
            CellType::Tet => &TET_E,
            CellType::Hex => &HEX_E,
            _ => &[],
        }
    }
    pub fn nedges(&self) -> usize {
        self.edges().len()
    }
    pub fn facet_type(&self) -> FacetType {
        match self {
            CellType::Line => FacetType::Point,
            CellType::Tri | CellType::Quad => FacetType::Line,
            CellType::Tet => FacetType::Tri,
            CellType::Hex => FacetType::Quad,
        }
    }
    /// Number of entities of kind 0=vertex, 1=edge (3D), 2=facet, 3=cell.
    pub fn nentities(&self, kind: usize) -> usize {
        match kind {
            0 => self.nverts(),
            1 => self.nedges(),
            2 => self.nfacets(),
            _ => 1,
        }
    }
    /// Local vertices of entity `ent` of kind `kind`.
    pub fn entity_vertices(&self, kind: usize, ent: usize) -> Vec<usize> {
        match kind {
            0 => vec![ent],
            1 => self.edges()[ent].to_vec(),
            2 => self.facets()[ent].to_vec(),
            _ => (0..self.nverts()).collect(),
        }
    }
    /// Centroid of an entity in reference coordinates.
    pub fn entity_centroid(&self, kind: usize, ent: usize) -> [f64; 3] {
        let vs = self.entity_vertices(kind, ent);
        let mut c = [0.0; 3];
        for &v in &vs {
            for d in 0..3 {
                c[d] += self.vertices()[v][d];
            }
        }
        for d in 0..3 {
            c[d] /= vs.len() as f64;
        }
        c
    }

    /// Geometric (P1/Q1) shape functions and reference gradients at `xi`.
    pub fn geom_basis(&self, xi: &[f64], vals: &mut [f64], grads: &mut [[f64; 3]]) {
        match self {
            CellType::Line => {
                vals[0] = 1.0 - xi[0];
                vals[1] = xi[0];
                grads[0] = [-1., 0., 0.];
                grads[1] = [1., 0., 0.];
            }
            CellType::Tri => {
                let (x, y) = (xi[0], xi[1]);
                vals[0] = 1.0 - x - y;
                vals[1] = x;
                vals[2] = y;
                grads[0] = [-1., -1., 0.];
                grads[1] = [1., 0., 0.];
                grads[2] = [0., 1., 0.];
            }
            CellType::Tet => {
                let (x, y, z) = (xi[0], xi[1], xi[2]);
                vals[0] = 1.0 - x - y - z;
                vals[1] = x;
                vals[2] = y;
                vals[3] = z;
                grads[0] = [-1., -1., -1.];
                grads[1] = [1., 0., 0.];
                grads[2] = [0., 1., 0.];
                grads[3] = [0., 0., 1.];
            }
            CellType::Quad | CellType::Hex => {
                let dim = self.dim();
                for (i, v) in self.vertices().iter().enumerate() {
                    let mut f = [0.0; 3];
                    let mut df = [0.0; 3];
                    for d in 0..dim {
                        if v[d] > 0.5 {
                            f[d] = xi[d];
                            df[d] = 1.0;
                        } else {
                            f[d] = 1.0 - xi[d];
                            df[d] = -1.0;
                        }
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

    /// Affine parametrisation of local facet `lf` from its own reference
    /// domain: returns (origin, columns of A). Facet reference domains are
    /// [0,1] (line), the unit triangle (tri) and [0,1]^2 (quad).
    pub fn facet_param(&self, lf: usize) -> ([f64; 3], Vec<[f64; 3]>) {
        let f = self.facets()[lf];
        let v = self.vertices();
        let a = v[f[0]];
        let sub = |x: [f64; 3], y: [f64; 3]| [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
        match self.facet_type() {
            FacetType::Point => (a, vec![]),
            FacetType::Line => (a, vec![sub(v[f[1]], a)]),
            FacetType::Tri => (a, vec![sub(v[f[1]], a), sub(v[f[2]], a)]),
            // cyclic quad a, b, c, d: x = a + s (b - a) + t (d - a)
            FacetType::Quad => (a, vec![sub(v[f[1]], a), sub(v[f[3]], a)]),
        }
    }

    /// Outward unit normal of local facet `lf` in reference coordinates.
    pub fn facet_normal(&self, lf: usize) -> [f64; 3] {
        let (a, cols) = self.facet_param(lf);
        let mut n = if self.dim() == 1 {
            [1.0, 0.0, 0.0]
        } else if self.dim() == 2 {
            [cols[0][1], -cols[0][0], 0.0]
        } else {
            let (u, w) = (cols[0], cols[1]);
            [
                u[1] * w[2] - u[2] * w[1],
                u[2] * w[0] - u[0] * w[2],
                u[0] * w[1] - u[1] * w[0],
            ]
        };
        let nn = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        for d in 0..3 {
            n[d] /= nn;
        }
        // orient away from the cell centroid
        let c = self.entity_centroid(3, 0);
        let s: f64 = (0..3).map(|d| (a[d] - c[d]) * n[d]).sum();
        if s < 0.0 {
            for d in 0..3 {
                n[d] = -n[d];
            }
        }
        n
    }
}
