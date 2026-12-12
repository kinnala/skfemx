//! Material-model benchmark: energy W(F), stress dW/dF and tangent d2W/dF2
//! (9 variables, 45 unique second derivatives) computed by
//!   * "tape":     the symbolic compiler (derivatives differentiated on the DAG)
//!   * "dual":     hyper-dual numbers interpreted over the *primal* tape
//!   * "numdual":  a compiled Rust kernel generic over num-dual's Dual2Vec
//!   * "analytic": hand-derived formulas (neo-Hookean only)
//! Output per point: [W, g(9), h(45, upper triangle row-major)] = 55 values.

use crate::form::{apply_func, build_tape, scalarize, CompiledForm, Dag, FormKind, Instr, TNode, Term};
use nalgebra::SVector;
use num_dual::{hessian, DualNum};
use std::collections::HashMap;
use std::time::Instant;

pub const NV: usize = 9;
pub const NH: usize = 45;
pub const NOUT: usize = 1 + NV + NH;

fn hidx(i: usize, j: usize) -> usize {
    // upper triangle, row-major, i <= j
    i * NV - i * (i + 1) / 2 + j
}

pub fn wrt() -> [Term; NV] {
    let mut t = [Term::H; NV];
    for k in 0..3 {
        for j in 0..3 {
            t[3 * k + j] = Term::Field { f: 0, c: 0, k: k as u8, d: 1 + j as u8 };
        }
    }
    t
}

pub struct EnergyForm {
    pub sym: CompiledForm,
    pub primal: CompiledForm,
}

pub fn compile_energy(nodes: &[TNode], root: usize) -> Result<EnergyForm, String> {
    let mut dag = Dag::default();
    let s = scalarize(&mut dag, nodes, root)?;
    if s.len() != 1 {
        return Err("energy must be scalar".into());
    }
    let s = s[0];
    let w = wrt();
    let mut outs = vec![s];
    let g: Vec<u32> = w.iter().map(|&t| dag.diff(s, t, &mut HashMap::new())).collect();
    outs.extend(&g);
    for i in 0..NV {
        // differentiate g_i once per variable j >= i (memo per variable)
        for j in i..NV {
            outs.push(dag.diff(g[i], w[j], &mut HashMap::new()));
        }
    }
    let raw = |v: &[u32]| v.iter().map(|&id| (None, None, id)).collect::<Vec<_>>();
    Ok(EnergyForm {
        sym: build_tape(&dag, raw(&outs), FormKind::Functional),
        primal: build_tape(&dag, raw(&[s]), FormKind::Functional),
    })
}

fn term_index(t: &Term) -> usize {
    match *t {
        Term::Field { k, d, .. } => 3 * k as usize + d as usize - 1,
        _ => panic!("energy may only depend on grad of the field"),
    }
}

/// Symbolic tape, evaluated in batches (the skfemx assembly code path).
pub fn eval_tape(f: &CompiledForm, x: &[f64], out: &mut [f64]) {
    let n = x.len() / NV;
    const B: usize = 256;
    let mut regs = vec![];
    let mut s = 0;
    while s < n {
        let e = (s + B).min(n);
        let len = e - s;
        f.eval(len, &mut regs, |t, o| {
            let k = term_index(t);
            for p in 0..len {
                o[p] = x[(s + p) * NV + k];
            }
        });
        for (oi, o) in f.outputs.iter().enumerate() {
            let r = &regs[o.reg as usize * len..(o.reg as usize + 1) * len];
            for p in 0..len {
                out[(s + p) * NOUT + oi] = r[p];
            }
        }
        s = e;
    }
}

/// Hyper-dual number with gradient and (symmetric) Hessian over 9 variables.
#[derive(Clone, Copy)]
struct HD {
    v: f64,
    g: [f64; NV],
    h: [f64; NH],
}

impl HD {
    fn cst(v: f64) -> HD {
        HD { v, g: [0.0; NV], h: [0.0; NH] }
    }
    fn var(v: f64, i: usize) -> HD {
        let mut d = HD::cst(v);
        d.g[i] = 1.0;
        d
    }
    fn is_const(&self) -> bool {
        self.g.iter().all(|&x| x == 0.0) && self.h.iter().all(|&x| x == 0.0)
    }
    fn axpy(&self, b: &HD, sb: f64) -> HD {
        let mut r = *self;
        r.v += sb * b.v;
        for i in 0..NV {
            r.g[i] += sb * b.g[i];
        }
        for i in 0..NH {
            r.h[i] += sb * b.h[i];
        }
        r
    }
    fn hmul(&self, b: &HD) -> HD {
        let a = self;
        let mut r = HD::cst(a.v * b.v);
        for i in 0..NV {
            r.g[i] = a.v * b.g[i] + b.v * a.g[i];
        }
        for i in 0..NV {
            for j in i..NV {
                let k = hidx(i, j);
                r.h[k] = a.v * b.h[k] + b.v * a.h[k] + a.g[i] * b.g[j] + a.g[j] * b.g[i];
            }
        }
        r
    }
    /// chain rule for a unary function with value f0 and derivatives f1, f2
    fn chain(&self, f0: f64, f1: f64, f2: f64) -> HD {
        let mut r = HD::cst(f0);
        for i in 0..NV {
            r.g[i] = f1 * self.g[i];
        }
        for i in 0..NV {
            for j in i..NV {
                let k = hidx(i, j);
                r.h[k] = f1 * self.h[k] + f2 * self.g[i] * self.g[j];
            }
        }
        r
    }
    fn func(&self, f: u8) -> HD {
        let x = self.v;
        let (f0, f1, f2) = match f {
            0 => (x.sin(), x.cos(), -x.sin()),
            1 => (x.cos(), -x.sin(), -x.cos()),
            2 => {
                let t = x.tan();
                (t, 1.0 + t * t, 2.0 * t * (1.0 + t * t))
            }
            3 => {
                let e = x.exp();
                (e, e, e)
            }
            4 => (x.ln(), 1.0 / x, -1.0 / (x * x)),
            5 => {
                let r = x.sqrt();
                (r, 0.5 / r, -0.25 / (r * x))
            }
            6 => (x.abs(), apply_func(11, x), 0.0),
            7 => {
                let t = x.tanh();
                (t, 1.0 - t * t, -2.0 * t * (1.0 - t * t))
            }
            8 => (x.sinh(), x.cosh(), x.sinh()),
            9 => (x.cosh(), x.sinh(), x.cosh()),
            10 => {
                let d = 1.0 + x * x;
                (x.atan(), 1.0 / d, -2.0 * x / (d * d))
            }
            11 => (apply_func(11, x), 0.0, 0.0),
            12 | 13 => {
                let d = 1.0 - x * x;
                let s = if f == 12 { 1.0 } else { -1.0 };
                (apply_func(f, x), s / d.sqrt(), s * x / (d * d.sqrt()))
            }
            _ => (f64::NAN, f64::NAN, f64::NAN),
        };
        self.chain(f0, f1, f2)
    }
    fn recip(&self) -> HD {
        let x = self.v;
        self.chain(1.0 / x, -1.0 / (x * x), 2.0 / (x * x * x))
    }
    fn pow(&self, b: &HD) -> HD {
        if b.is_const() {
            let (x, c) = (self.v, b.v);
            self.chain(x.powf(c), c * x.powf(c - 1.0), c * (c - 1.0) * x.powf(c - 2.0))
        } else {
            b.hmul(&self.func(4)).func(3)
        }
    }
}

/// Hyper-dual numbers interpreted over the primal tape, one point at a time.
pub fn eval_dual(f: &CompiledForm, x: &[f64], out: &mut [f64]) {
    let n = x.len() / NV;
    let mut regs = vec![HD::cst(0.0); f.nregs];
    let consts: Vec<(usize, HD)> = f.consts.iter().map(|&(r, v)| (r as usize, HD::cst(v))).collect();
    let terms: Vec<(usize, usize)> = f.terms.iter().map(|(r, t)| (*r as usize, term_index(t))).collect();
    let oreg = f.outputs[0].reg as usize;
    for p in 0..n {
        for &(r, c) in &consts {
            regs[r] = c;
        }
        for &(r, k) in &terms {
            regs[r] = HD::var(x[p * NV + k], k);
        }
        for ins in &f.tape {
            match *ins {
                Instr::Add(r, a, b) => regs[r as usize] = regs[a as usize].axpy(&regs[b as usize], 1.0),
                Instr::Mul(r, a, b) => regs[r as usize] = regs[a as usize].hmul(&regs[b as usize]),
                Instr::Neg(r, a) => regs[r as usize] = HD::cst(0.0).axpy(&regs[a as usize], -1.0),
                Instr::Div(r, a, b) => regs[r as usize] = regs[a as usize].hmul(&regs[b as usize].recip()),
                Instr::Pow(r, a, b) => regs[r as usize] = regs[a as usize].pow(&regs[b as usize]),
                Instr::Func(r, fid, a) => regs[r as usize] = regs[a as usize].func(fid),
            }
        }
        let o = &regs[oreg];
        let dst = &mut out[p * NOUT..(p + 1) * NOUT];
        dst[0] = o.v;
        dst[1..1 + NV].copy_from_slice(&o.g);
        dst[1 + NV..].copy_from_slice(&o.h);
    }
}

// ----------------------------------------------------------- material laws --

pub const MU: f64 = 1.0;
pub const LAMBDA: f64 = 10.0;

fn det3<D: DualNum<Primitive = f64> + Copy>(f: &[D; 9]) -> D {
    f[0] * (f[4] * f[8] - f[5] * f[7]) - f[1] * (f[3] * f[8] - f[5] * f[6]) + f[2] * (f[3] * f[7] - f[4] * f[6])
}

fn cauchy_green<D: DualNum<Primitive = f64> + Copy>(f: &[D; 9]) -> [D; 9] {
    let mut c = [D::from(0.0); 9];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = D::from(0.0);
            for k in 0..3 {
                s += f[3 * k + i] * f[3 * k + j];
            }
            c[3 * i + j] = s;
        }
    }
    c
}

/// Compressible neo-Hookean: mu/2 (I1 - 3) - mu ln J + lambda/2 (ln J)^2
pub fn neohooke<D: DualNum<Primitive = f64> + Copy>(f: &[D; 9]) -> D {
    let i1 = f.iter().fold(D::from(0.0), |s, &x| s + x * x);
    let lnj = det3(f).ln();
    (i1 - 3.0) * (0.5 * MU) - lnj * MU + lnj * lnj * (0.5 * LAMBDA)
}

/// Mooney-Rivlin (isochoric invariants) + HGO-type exponential fibre term
/// + volumetric penalty.
pub fn aniso<D: DualNum<Primitive = f64> + Copy>(f: &[D; 9]) -> D {
    let (c10, c01, k1, k2, kappa) = (1.0, 0.5, 2.0, 3.0, 100.0);
    let a = [std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2, 0.0];
    let c = cauchy_green(f);
    let j = det3(f);
    let i1 = c[0] + c[4] + c[8];
    let trc2 = c.iter().fold(D::from(0.0), |s, &x| s + x * x);
    let i2 = (i1 * i1 - trc2) * 0.5;
    let mut i4 = D::from(0.0);
    for p in 0..3 {
        for q in 0..3 {
            i4 += c[3 * p + q] * (a[p] * a[q]);
        }
    }
    let i1b = i1 * j.powf(-2.0 / 3.0);
    let i2b = i2 * j.powf(-4.0 / 3.0);
    let e = i4 - 1.0;
    (i1b - 3.0) * c10 + (i2b - 3.0) * c01 + ((e * e * k2).exp() - 1.0) * (k1 / (2.0 * k2))
        + (j - 1.0) * (j - 1.0) * (0.5 * kappa)
}

pub fn eval_numdual(model: &str, x: &[f64], out: &mut [f64]) -> Result<(), String> {
    let n = x.len() / NV;
    for p in 0..n {
        let v = SVector::<f64, 9>::from_column_slice(&x[p * NV..(p + 1) * NV]);
        let (w, g, h) = match model {
            "neohooke" => hessian(|y: SVector<_, 9>| neohooke(&std::array::from_fn(|i| y[i])), &v),
            "aniso" => hessian(|y: SVector<_, 9>| aniso(&std::array::from_fn(|i| y[i])), &v),
            _ => return Err(format!("no compiled kernel for '{model}'")),
        };
        let dst = &mut out[p * NOUT..(p + 1) * NOUT];
        dst[0] = w;
        for i in 0..NV {
            dst[1 + i] = g[i];
            for j in i..NV {
                dst[1 + NV + hidx(i, j)] = h[(i, j)];
            }
        }
    }
    Ok(())
}

/// Hand-derived neo-Hookean: P = mu F + (lambda ln J - mu) F^-T,
/// A_iJkL = mu d_ik d_JL + lambda G_iJ G_kL - (lambda ln J - mu) G_iL G_kJ, G = F^-T.
pub fn eval_analytic(x: &[f64], out: &mut [f64]) {
    let n = x.len() / NV;
    for p in 0..n {
        let f: [f64; 9] = std::array::from_fn(|i| x[p * NV + i]);
        let j = det3(&f);
        let lnj = j.ln();
        // G = F^-T = cof(F) / J
        let mut g = [0.0; 9];
        for a in 0..3 {
            for b in 0..3 {
                let (a1, a2, b1, b2) = ((a + 1) % 3, (a + 2) % 3, (b + 1) % 3, (b + 2) % 3);
                g[3 * a + b] = (f[3 * a1 + b1] * f[3 * a2 + b2] - f[3 * a1 + b2] * f[3 * a2 + b1]) / j;
            }
        }
        let i1: f64 = f.iter().map(|v| v * v).sum();
        let s = LAMBDA * lnj - MU;
        let dst = &mut out[p * NOUT..(p + 1) * NOUT];
        dst[0] = 0.5 * MU * (i1 - 3.0) - MU * lnj + 0.5 * LAMBDA * lnj * lnj;
        for a in 0..9 {
            dst[1 + a] = MU * f[a] + s * g[a];
        }
        for a in 0..9 {
            let (i, jj) = (a / 3, a % 3);
            for b in a..9 {
                let (k, l) = (b / 3, b % 3);
                let id = if i == k && jj == l { MU } else { 0.0 };
                dst[1 + NV + hidx(a, b)] = id + LAMBDA * g[a] * g[b] - s * g[3 * i + l] * g[3 * k + jj];
            }
        }
    }
}

// ---- the same models compiled with the symmetric hyper-dual type HD ------

use std::ops::{Add, Mul, Neg, Sub};
impl Add for HD { type Output = HD; #[inline(always)] fn add(self, b: HD) -> HD { HD::axpy(&self, &b, 1.0) } }
impl Sub for HD { type Output = HD; #[inline(always)] fn sub(self, b: HD) -> HD { HD::axpy(&self, &b, -1.0) } }
impl Mul for HD { type Output = HD; #[inline(always)] fn mul(self, b: HD) -> HD { HD::hmul(&self, &b) } }
impl Neg for HD { type Output = HD; #[inline(always)] fn neg(self) -> HD { HD::cst(0.0).axpy(&self, -1.0) } }
impl Add<f64> for HD { type Output = HD; #[inline(always)] fn add(mut self, b: f64) -> HD { self.v += b; self } }
impl Sub<f64> for HD { type Output = HD; #[inline(always)] fn sub(mut self, b: f64) -> HD { self.v -= b; self } }
impl Mul<f64> for HD {
    type Output = HD;
    #[inline(always)]
    fn mul(mut self, b: f64) -> HD {
        self.v *= b;
        for x in self.g.iter_mut() { *x *= b; }
        for x in self.h.iter_mut() { *x *= b; }
        self
    }
}

#[inline(always)]
fn hd_det(f: &[HD; 9]) -> HD {
    f[0] * (f[4] * f[8] - f[5] * f[7]) - f[1] * (f[3] * f[8] - f[5] * f[6]) + f[2] * (f[3] * f[7] - f[4] * f[6])
}

fn hd_neohooke(f: &[HD; 9]) -> HD {
    let mut i1 = HD::cst(0.0);
    for x in f { i1 = i1 + *x * *x; }
    let lnj = hd_det(f).func(4);
    (i1 - 3.0) * (0.5 * MU) - lnj * MU + lnj * lnj * (0.5 * LAMBDA)
}

fn hd_aniso(f: &[HD; 9]) -> HD {
    let (c10, c01, k1, k2, kappa) = (1.0, 0.5, 2.0, 3.0, 100.0);
    let a = [std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2, 0.0];
    let mut c = [HD::cst(0.0); 9];
    for i in 0..3 { for j in 0..3 { for k in 0..3 { c[3 * i + j] = c[3 * i + j] + f[3 * k + i] * f[3 * k + j]; } } }
    let j = hd_det(f);
    let i1 = c[0] + c[4] + c[8];
    let mut trc2 = HD::cst(0.0);
    for x in &c { trc2 = trc2 + *x * *x; }
    let i2 = (i1 * i1 - trc2) * 0.5;
    let mut i4 = HD::cst(0.0);
    for p in 0..3 { for q in 0..3 { i4 = i4 + c[3 * p + q] * (a[p] * a[q]); } }
    let i1b = i1 * j.pow(&HD::cst(-2.0 / 3.0));
    let i2b = i2 * j.pow(&HD::cst(-4.0 / 3.0));
    let e = i4 - 1.0;
    (i1b - 3.0) * c10 + (i2b - 3.0) * c01 + ((e * e * k2).func(3) - 1.0) * (k1 / (2.0 * k2)) + (j - 1.0) * (j - 1.0) * (0.5 * kappa)
}

pub fn eval_hd_compiled(model: &str, x: &[f64], out: &mut [f64]) -> Result<(), String> {
    let n = x.len() / NV;
    let w: fn(&[HD; 9]) -> HD = match model {
        "neohooke" => hd_neohooke,
        "aniso" => hd_aniso,
        _ => return Err(format!("no compiled kernel for '{model}'")),
    };
    for p in 0..n {
        let f: [HD; 9] = std::array::from_fn(|i| HD::var(x[p * NV + i], i));
        let o = w(&f);
        let dst = &mut out[p * NOUT..(p + 1) * NOUT];
        dst[0] = o.v;
        dst[1..1 + NV].copy_from_slice(&o.g);
        dst[1 + NV..].copy_from_slice(&o.h);
    }
    Ok(())
}

pub fn run(form: &EnergyForm, model: &str, method: &str, x: &[f64], out: &mut [f64]) -> Result<f64, String> {
    let t = Instant::now();
    match method {
        "tape" => eval_tape(&form.sym, x, out),
        "dual" => eval_dual(&form.primal, x, out),
        "numdual" => eval_numdual(model, x, out)?,
        "hd-compiled" => eval_hd_compiled(model, x, out)?,
        "analytic" if model == "neohooke" => eval_analytic(x, out),
        _ => return Err(format!("unknown method '{method}' for model '{model}'")),
    }
    Ok(t.elapsed().as_secs_f64())
}
