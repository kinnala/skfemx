//! Handwritten element kernels for the predefined forms of `skfemx.models`
//! on straight-sided simplices.
//!
//! On an affine cell the physical gradients are `A^T grad_ref` with the
//! constant `A = J^-1`, so every integral is a contraction of reference
//! tensors computed once per assembly, with the basis' own quadrature:
//!
//! * `R^ab_ij = sum_q w_q dphi_i/dxi_a dphi_j/dxi_b`, `M_ij = sum_q w_q phi_i phi_j`;
//! * Laplace: `K_ij = |det J| sum_ab C_ab R^ab_ij` with `C = A A^T`;
//! * mass: `K_ij = |det J| M_ij`;
//! * elasticity, test `(i, k)`, trial `(j, l)`, with
//!   `S^mn_ij = |det J| sum_ab A_am A_bn R^ab_ij`:
//!   `K = mu delta_kl sum_m S^mm_ij + mu S^lk_ij + lambda S^kl_ij`.
//!
//! Per element this needs `J`, `det J`, `J^-1` and `dim^2` (elasticity:
//! `2 dim^3`) multiples of small reference matrices, instead of the
//! geometry, physical gradients and tables at every quadrature point of the
//! generic path. The results equal the generic path up to rounding; the
//! generic path is used whenever a kernel does not apply (non-affine or
//! embedded cells, facets, other elements, different trial and test
//! elements).

use crate::assemble::Basis;
use crate::element::MapKind;
use crate::form::{CompiledForm, FormKind, Kernel};
use crate::geometry::square_inverse;

pub struct Prep {
    kernel: Kernel,
    dim: usize,
    /// scalar functions per element
    ns: usize,
    /// local DOFs of the element
    nb: usize,
    /// `R[(a * dim + b) * ns * ns + i * ns + j]`
    r: Vec<f64>,
    /// `M[i * ns + j]`
    m: Vec<f64>,
    /// local DOF of (scalar function s, vector component k): `pos[s * vdim + k]`
    pos: Vec<usize>,
    vdim: usize,
    /// reference gradients of the vertex shape functions (constant)
    vgrad: Vec<[f64; 3]>,
}

/// The kernel of `form` for the bases, if it applies.
pub fn prepare(form: &CompiledForm, ubasis: &Basis, vbasis: &Basis) -> Option<Prep> {
    let kernel = form.kernel?;
    if form.kind != FormKind::Bilinear || vbasis.is_facet() || ubasis.elem.spec != vbasis.elem.spec {
        return None;
    }
    let mesh = &vbasis.mesh;
    let dim = mesh.tdim();
    if !mesh.affine() || mesh.gdim != dim {
        return None;
    }
    let elem = &vbasis.elem;
    if elem.composite || elem.comps.len() != 1 || !elem.transforms.is_empty() {
        return None;
    }
    let c = &elem.comps[0];
    if c.map() != MapKind::Identity {
        return None;
    }
    let ok = match kernel {
        Kernel::Laplace | Kernel::Mass => !c.vector,
        Kernel::VectorLaplace => c.vector,
        Kernel::Elasticity { .. } => c.vector && c.vdim == dim,
    };
    if !ok {
        return None;
    }
    let ns = c.scalar.nbfun();
    let tab = &vbasis.tables[0];
    let mut r = vec![0.0; dim * dim * ns * ns];
    let mut m = vec![0.0; ns * ns];
    let (mut v, mut g) = (vec![0.0; ns], vec![[0.0; 3]; ns]);
    for (x, &w) in tab.points.iter().zip(&tab.weights) {
        c.scalar.eval(x, &mut v, &mut g);
        for i in 0..ns {
            for j in 0..ns {
                m[i * ns + j] += w * v[i] * v[j];
                for a in 0..dim {
                    for b in 0..dim {
                        r[(a * dim + b) * ns * ns + i * ns + j] += w * g[i][a] * g[j][b];
                    }
                }
            }
        }
    }
    let nvc = mesh.nvc();
    let (mut gv, mut vgrad) = (vec![0.0; nvc], vec![[0.0; 3]; nvc]);
    mesh.cell.geom_basis(&mesh.cell.entity_centroid(3, 0), &mut gv, &mut vgrad);
    let loc: Vec<(usize, usize)> = elem.local.iter().map(|ld| (ld.s, ld.k)).collect();
    let vdim = c.vdim;
    let mut pos = vec![0; ns * vdim];
    for (j, &(s, k)) in loc.iter().enumerate() {
        pos[s * vdim + k] = j;
    }
    Some(Prep { kernel, dim, ns, nb: elem.nbfun(), r, m, pos, vdim, vgrad })
}

impl Prep {
    /// Element matrix of cell `e` into `out` (`nb x nb`, row = test DOF);
    /// `tmp` is a work buffer.
    pub fn element(&self, basis: &Basis, e: usize, out: &mut Vec<f64>, tmp: &mut Vec<f64>) {
        let (dim, ns, nb) = (self.dim, self.ns, self.nb);
        let mesh = &basis.mesh;
        let mut j = [[0.0; 3]; 3];
        for (i, &vtx) in mesh.cell_vertices(e).iter().enumerate() {
            let x = mesh.vertex(vtx);
            let gr = self.vgrad[i];
            for a in 0..dim {
                for b in 0..dim {
                    j[a][b] += x[a] * gr[b];
                }
            }
        }
        // A[a][m] = d xi_a / d x_m
        let (det, a) = square_inverse(&j, dim);
        let ad = det.abs();
        // every kernel writes all entries it uses (the zero blocks of
        // vector_laplace stay zero), so the buffer is zeroed only once
        if out.len() != nb * nb {
            out.clear();
            out.resize(nb * nb, 0.0);
        }
        let nn = ns * ns;
        let laplace = |tmp: &mut Vec<f64>| {
            // tmp[i * ns + j] = |det J| sum_ab C_ab R^ab_ij (no zeroing: the
            // first term is assigned)
            tmp.resize(nn, 0.0);
            for p in 0..dim {
                for q in 0..dim {
                    let mut c = 0.0;
                    for m in 0..dim {
                        c += a[p][m] * a[q][m];
                    }
                    let c = ad * c;
                    let rr = &self.r[(p * dim + q) * nn..(p * dim + q + 1) * nn];
                    if p == 0 && q == 0 {
                        for (t, x) in tmp.iter_mut().zip(rr) {
                            *t = c * x;
                        }
                    } else {
                        for (t, x) in tmp.iter_mut().zip(rr) {
                            *t += c * x;
                        }
                    }
                }
            }
        };
        match self.kernel {
            Kernel::Mass => {
                for (o, x) in out.iter_mut().zip(&self.m) {
                    *o = ad * x;
                }
            }
            Kernel::Laplace => {
                laplace(tmp);
                out.copy_from_slice(tmp);
            }
            Kernel::VectorLaplace => {
                laplace(tmp);
                // the same scalar block on the diagonal of each component
                let (pos, vd) = (&self.pos, self.vdim);
                for k in 0..vd {
                    for i in 0..ns {
                        let row = pos[i * vd + k] * nb;
                        for j in 0..ns {
                            out[row + pos[j * vd + k]] = tmp[i * ns + j];
                        }
                    }
                }
            }
            Kernel::Elasticity { lambda, mu } => {
                // T^an = sum_b A_bn R^ab, then S^mn = |det J| sum_a A_am T^an
                let d2 = dim * dim;
                tmp.resize(2 * d2 * nn + nn, 0.0);
                let (t, rest) = tmp.split_at_mut(d2 * nn);
                let (s, tr) = rest.split_at_mut(d2 * nn);
                for p in 0..dim {
                    for n in 0..dim {
                        let tt = &mut t[(p * dim + n) * nn..(p * dim + n + 1) * nn];
                        for b in 0..dim {
                            let c = a[b][n];
                            let rr = &self.r[(p * dim + b) * nn..(p * dim + b + 1) * nn];
                            if b == 0 {
                                for (x, y) in tt.iter_mut().zip(rr) {
                                    *x = c * y;
                                }
                            } else {
                                for (x, y) in tt.iter_mut().zip(rr) {
                                    *x += c * y;
                                }
                            }
                        }
                    }
                }
                for m in 0..dim {
                    for n in 0..dim {
                        let ss = &mut s[(m * dim + n) * nn..(m * dim + n + 1) * nn];
                        for p in 0..dim {
                            let c = ad * a[p][m];
                            let tt = &t[(p * dim + n) * nn..(p * dim + n + 1) * nn];
                            if p == 0 {
                                for (x, y) in ss.iter_mut().zip(tt) {
                                    *x = c * y;
                                }
                            } else {
                                for (x, y) in ss.iter_mut().zip(tt) {
                                    *x += c * y;
                                }
                            }
                        }
                    }
                }
                // trace sum_m S^mm, once
                tr.copy_from_slice(&s[..nn]);
                for m in 1..dim {
                    for (x, y) in tr.iter_mut().zip(&s[(m * dim + m) * nn..(m * dim + m + 1) * nn]) {
                        *x += y;
                    }
                }
                // block (test component k, trial component l):
                // mu S^lk + lambda S^kl (+ mu trace on the diagonal)
                let (pos, vd) = (&self.pos, self.vdim);
                for k in 0..dim {
                    for l in 0..dim {
                        let slk = &s[(l * dim + k) * nn..(l * dim + k + 1) * nn];
                        let skl = &s[(k * dim + l) * nn..(k * dim + l + 1) * nn];
                        for i in 0..ns {
                            let row = pos[i * vd + k] * nb;
                            let (a_, b_, t_) = (&slk[i * ns..(i + 1) * ns], &skl[i * ns..(i + 1) * ns], &tr[i * ns..(i + 1) * ns]);
                            for j in 0..ns {
                                let mut v = mu * a_[j] + lambda * b_[j];
                                if k == l {
                                    v += mu * t_[j];
                                }
                                out[row + pos[j * vd + l]] = v;
                            }
                        }
                    }
                }
            }
        }
    }
}
