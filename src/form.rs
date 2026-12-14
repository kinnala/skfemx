//! Form compiler.
//!
//! Python sends a small tensor expression tree (elementwise ops, gather,
//! stack, sum and terminals). It is scalarised into a hash-consed scalar DAG
//! with algebraic simplification. For bilinear forms, the coefficient of every
//! (trial terminal, test terminal) pair is extracted by symbolic
//! differentiation; linear forms likewise for test terminals. The coefficient
//! expressions (which only depend on x, n, h and interpolated fields) are then
//! flattened into a register tape that is evaluated in batches.

use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Term {
    /// role 0 = trial, 1 = test; `d`: 0 value, 1..=3 partial derivative
    /// d/dx_(d-1), 4 divergence, 5..=7 curl component (d - 5), the last two
    /// for elements that provide div/curl tables (none yet: `div` and `curl`
    /// of H1 functions are formed from the gradient)
    Arg { role: u8, c: u16, k: u8, d: u8 },
    Field { f: u16, c: u16, k: u8, d: u8 },
    /// quadrature-point data: array `a`, flattened leading-index component `c`
    QData { a: u16, c: u32 },
    X(u8),
    /// facet normal, or the cell normal of curves in 2D and surfaces in 3D
    N(u8),
    /// unit tangent of curves
    T(u8),
    H,
}

impl Term {
    pub fn is_arg(&self) -> bool {
        matches!(self, Term::Arg { .. })
    }
    pub fn role(&self) -> Option<u8> {
        match self {
            Term::Arg { role, .. } => Some(*role),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SNode {
    Const(u64),
    Term(Term),
    Add(u32, u32),
    Mul(u32, u32),
    Neg(u32),
    Div(u32, u32),
    Pow(u32, u32),
    Func(u8, u32),
}

pub const FUNCS: [&str; 14] = [
    "sin", "cos", "tan", "exp", "log", "sqrt", "abs", "tanh", "sinh", "cosh", "arctan", "sign", "arcsin",
    "arccos",
];

pub fn apply_func(f: u8, x: f64) -> f64 {
    match f {
        0 => x.sin(),
        1 => x.cos(),
        2 => x.tan(),
        3 => x.exp(),
        4 => x.ln(),
        5 => x.sqrt(),
        6 => x.abs(),
        7 => x.tanh(),
        8 => x.sinh(),
        9 => x.cosh(),
        10 => x.atan(),
        11 => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        12 => x.asin(),
        13 => x.acos(),
        _ => f64::NAN,
    }
}

#[derive(Default)]
pub struct Dag {
    pub nodes: Vec<SNode>,
    map: HashMap<SNode, u32>,
}

impl Dag {
    fn intern(&mut self, n: SNode) -> u32 {
        if let Some(&id) = self.map.get(&n) {
            return id;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(n);
        self.map.insert(n, id);
        id
    }
    pub fn cst(&mut self, v: f64) -> u32 {
        // normalise -0.0
        let v = if v == 0.0 { 0.0 } else { v };
        self.intern(SNode::Const(v.to_bits()))
    }
    pub fn term(&mut self, t: Term) -> u32 {
        self.intern(SNode::Term(t))
    }
    pub fn as_const(&self, id: u32) -> Option<f64> {
        match self.nodes[id as usize] {
            SNode::Const(b) => Some(f64::from_bits(b)),
            _ => None,
        }
    }
    pub fn is_zero(&self, id: u32) -> bool {
        self.as_const(id) == Some(0.0)
    }
    pub fn add(&mut self, a: u32, b: u32) -> u32 {
        match (self.as_const(a), self.as_const(b)) {
            (Some(x), Some(y)) => return self.cst(x + y),
            (Some(x), _) if x == 0.0 => return b,
            (_, Some(y)) if y == 0.0 => return a,
            _ => {}
        }
        let (a, b) = if a <= b { (a, b) } else { (b, a) };
        self.intern(SNode::Add(a, b))
    }
    pub fn mul(&mut self, a: u32, b: u32) -> u32 {
        match (self.as_const(a), self.as_const(b)) {
            (Some(x), Some(y)) => return self.cst(x * y),
            (Some(x), _) if x == 0.0 => return a,
            (_, Some(y)) if y == 0.0 => return b,
            (Some(x), _) if x == 1.0 => return b,
            (_, Some(y)) if y == 1.0 => return a,
            (Some(x), _) if x == -1.0 => return self.neg(b),
            (_, Some(y)) if y == -1.0 => return self.neg(a),
            _ => {}
        }
        let (a, b) = if a <= b { (a, b) } else { (b, a) };
        self.intern(SNode::Mul(a, b))
    }
    pub fn neg(&mut self, a: u32) -> u32 {
        if let Some(x) = self.as_const(a) {
            return self.cst(-x);
        }
        if let SNode::Neg(inner) = self.nodes[a as usize] {
            return inner;
        }
        self.intern(SNode::Neg(a))
    }
    pub fn sub(&mut self, a: u32, b: u32) -> u32 {
        let nb = self.neg(b);
        self.add(a, nb)
    }
    pub fn div(&mut self, a: u32, b: u32) -> u32 {
        match (self.as_const(a), self.as_const(b)) {
            (Some(x), Some(y)) => return self.cst(x / y),
            (Some(x), _) if x == 0.0 => return a,
            (_, Some(y)) if y == 1.0 => return a,
            (_, Some(y)) => {
                let inv = self.cst(1.0 / y);
                return self.mul(a, inv);
            }
            _ => {}
        }
        self.intern(SNode::Div(a, b))
    }
    pub fn pow(&mut self, a: u32, b: u32) -> u32 {
        match (self.as_const(a), self.as_const(b)) {
            (Some(x), Some(y)) => return self.cst(x.powf(y)),
            (_, Some(y)) if y == 0.0 => return self.cst(1.0),
            (_, Some(y)) if y == 1.0 => return a,
            (_, Some(y)) if y == 2.0 => return self.mul(a, a),
            _ => {}
        }
        self.intern(SNode::Pow(a, b))
    }
    pub fn func(&mut self, f: u8, a: u32) -> u32 {
        if let Some(x) = self.as_const(a) {
            return self.cst(apply_func(f, x));
        }
        self.intern(SNode::Func(f, a))
    }

    /// d(id)/d(t), memoised.
    pub fn diff(&mut self, id: u32, t: Term, memo: &mut HashMap<u32, u32>) -> u32 {
        if let Some(&r) = memo.get(&id) {
            return r;
        }
        let r = match self.nodes[id as usize] {
            SNode::Const(_) => self.cst(0.0),
            SNode::Term(s) => self.cst(if s == t { 1.0 } else { 0.0 }),
            SNode::Add(a, b) => {
                let (da, db) = (self.diff(a, t, memo), self.diff(b, t, memo));
                self.add(da, db)
            }
            SNode::Mul(a, b) => {
                let (da, db) = (self.diff(a, t, memo), self.diff(b, t, memo));
                let x = self.mul(da, b);
                let y = self.mul(a, db);
                self.add(x, y)
            }
            SNode::Neg(a) => {
                let da = self.diff(a, t, memo);
                self.neg(da)
            }
            SNode::Div(a, b) => {
                // (a/b)' = a'/b - a b' / b^2
                let (da, db) = (self.diff(a, t, memo), self.diff(b, t, memo));
                let x = self.div(da, b);
                let ab = self.mul(a, db);
                let bb = self.mul(b, b);
                let y = self.div(ab, bb);
                self.sub(x, y)
            }
            SNode::Pow(a, b) => {
                let da = self.diff(a, t, memo);
                let db = self.diff(b, t, memo);
                if let Some(c) = self.as_const(b) {
                    let cm1 = self.cst(c - 1.0);
                    let p = self.pow(a, cm1);
                    let cc = self.cst(c);
                    let x = self.mul(cc, p);
                    self.mul(x, da)
                } else {
                    // a^b (b' ln a + b a'/a)
                    let ln = self.func(4, a);
                    let x = self.mul(db, ln);
                    let bda = self.mul(b, da);
                    let y = self.div(bda, a);
                    let s = self.add(x, y);
                    self.mul(id, s)
                }
            }
            SNode::Func(f, a) => {
                let da = self.diff(a, t, memo);
                if self.is_zero(da) {
                    da
                } else {
                    let g = match f {
                        0 => self.func(1, a),
                        1 => {
                            let s = self.func(0, a);
                            self.neg(s)
                        }
                        2 => {
                            let one = self.cst(1.0);
                            let tt = self.mul(id, id);
                            self.add(one, tt)
                        }
                        3 => id,
                        4 => {
                            let one = self.cst(1.0);
                            self.div(one, a)
                        }
                        5 => {
                            let h = self.cst(0.5);
                            self.div(h, id)
                        }
                        6 => self.func(11, a),
                        7 => {
                            let one = self.cst(1.0);
                            let tt = self.mul(id, id);
                            self.sub(one, tt)
                        }
                        8 => self.func(9, a),
                        9 => self.func(8, a),
                        10 => {
                            let one = self.cst(1.0);
                            let aa = self.mul(a, a);
                            let den = self.add(one, aa);
                            self.div(one, den)
                        }
                        11 => self.cst(0.0),
                        12 | 13 => {
                            let one = self.cst(1.0);
                            let aa = self.mul(a, a);
                            let r = self.sub(one, aa);
                            let s = self.func(5, r);
                            let q = self.div(one, s);
                            if f == 12 {
                                q
                            } else {
                                self.neg(q)
                            }
                        }
                        _ => self.cst(f64::NAN),
                    };
                    self.mul(g, da)
                }
            }
        };
        memo.insert(id, r);
        r
    }

    /// Replace terms satisfying `pred` by zero.
    pub fn zero_out(&mut self, id: u32, pred: &dyn Fn(&Term) -> bool, memo: &mut HashMap<u32, u32>) -> u32 {
        if let Some(&r) = memo.get(&id) {
            return r;
        }
        let r = match self.nodes[id as usize] {
            SNode::Const(_) => id,
            SNode::Term(t) => {
                if pred(&t) {
                    self.cst(0.0)
                } else {
                    id
                }
            }
            SNode::Add(a, b) => {
                let (x, y) = (self.zero_out(a, pred, memo), self.zero_out(b, pred, memo));
                self.add(x, y)
            }
            SNode::Mul(a, b) => {
                let (x, y) = (self.zero_out(a, pred, memo), self.zero_out(b, pred, memo));
                self.mul(x, y)
            }
            SNode::Neg(a) => {
                let x = self.zero_out(a, pred, memo);
                self.neg(x)
            }
            SNode::Div(a, b) => {
                let (x, y) = (self.zero_out(a, pred, memo), self.zero_out(b, pred, memo));
                self.div(x, y)
            }
            SNode::Pow(a, b) => {
                let (x, y) = (self.zero_out(a, pred, memo), self.zero_out(b, pred, memo));
                self.pow(x, y)
            }
            SNode::Func(f, a) => {
                let x = self.zero_out(a, pred, memo);
                self.func(f, x)
            }
        };
        memo.insert(id, r);
        r
    }

    pub fn terms(&self, roots: &[u32]) -> HashSet<Term> {
        let mut seen = HashSet::new();
        let mut out = HashSet::new();
        let mut stack: Vec<u32> = roots.to_vec();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            match self.nodes[id as usize] {
                SNode::Const(_) => {}
                SNode::Term(t) => {
                    out.insert(t);
                }
                SNode::Add(a, b) | SNode::Mul(a, b) | SNode::Div(a, b) | SNode::Pow(a, b) => {
                    stack.push(a);
                    stack.push(b)
                }
                SNode::Neg(a) | SNode::Func(_, a) => stack.push(a),
            }
        }
        out
    }
}

/// Node of the incoming tensor expression tree.
pub struct TNode {
    pub op: String,
    pub args: Vec<usize>,
    pub ints: Vec<i64>,
    pub floats: Vec<f64>,
    pub shape: Vec<usize>,
}

fn size(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Scalarise the tensor tree: returns flattened (row-major) scalar ids of the root.
pub fn scalarize(dag: &mut Dag, nodes: &[TNode], root: usize) -> Result<Vec<u32>, String> {
    let mut vals: Vec<Vec<u32>> = Vec::with_capacity(nodes.len());
    for (i, n) in nodes.iter().enumerate() {
        if n.args.iter().any(|&a| a >= i) {
            return Err("expression nodes must be topologically ordered".into());
        }
        let sz = size(&n.shape);
        let get = |j: usize| -> &Vec<u32> { &vals[n.args[j]] };
        let v: Vec<u32> = match n.op.as_str() {
            "const" => vec![dag.cst(n.floats[0]); sz],
            "trial" | "test" | "field" => {
                let role = if n.op == "trial" { 0 } else { 1 };
                let (f, c, d) = if n.op == "field" {
                    (n.ints[0] as u16, n.ints[1] as u16, n.ints[2] as u8)
                } else {
                    (0, n.ints[0] as u16, n.ints[1] as u8)
                };
                (0..sz)
                    .map(|i| {
                        // d: 0 value, 1 gradient, 2 divergence, 3 curl
                        let (k, dd) = if d == 0 {
                            (i as u8, 0u8)
                        } else if d == 2 {
                            (0u8, 4u8)
                        } else if d == 3 {
                            (0u8, 5 + i as u8)
                        } else if n.shape.len() <= 1 {
                            (0u8, 1 + i as u8)
                        } else {
                            let dim = *n.shape.last().unwrap();
                            ((i / dim) as u8, 1 + (i % dim) as u8)
                        };
                        let t = if n.op == "field" {
                            Term::Field { f, c, k, d: dd }
                        } else {
                            Term::Arg { role, c, k, d: dd }
                        };
                        dag.term(t)
                    })
                    .collect()
            }
            "qdata" => {
                let a = n.ints[0] as u16;
                (0..sz.max(1)).map(|i| dag.term(Term::QData { a, c: i as u32 })).collect()
            }
            "x" => (0..sz).map(|i| dag.term(Term::X(i as u8))).collect(),
            "n" => (0..sz).map(|i| dag.term(Term::N(i as u8))).collect(),
            "t" => (0..sz).map(|i| dag.term(Term::T(i as u8))).collect(),
            "h" => vec![dag.term(Term::H)],
            "add" | "sub" | "mul" | "div" | "pow" => {
                let (a, b) = (get(0).clone(), get(1).clone());
                if !(a.len() == b.len() || a.len() == 1 || b.len() == 1) {
                    return Err(format!("shape mismatch in '{}'", n.op));
                }
                (0..sz)
                    .map(|i| {
                        let x = if a.len() == 1 { a[0] } else { a[i] };
                        let y = if b.len() == 1 { b[0] } else { b[i] };
                        match n.op.as_str() {
                            "add" => dag.add(x, y),
                            "sub" => dag.sub(x, y),
                            "mul" => dag.mul(x, y),
                            "div" => dag.div(x, y),
                            _ => dag.pow(x, y),
                        }
                    })
                    .collect()
            }
            "neg" => get(0).clone().into_iter().map(|x| dag.neg(x)).collect(),
            "func" => {
                let f = n.ints[0] as u8;
                get(0).clone().into_iter().map(|x| dag.func(f, x)).collect()
            }
            "gather" => {
                let a = get(0);
                let mut out = vec![];
                for &ix in &n.ints {
                    out.push(*a.get(ix as usize).ok_or("gather index out of range")?);
                }
                out
            }
            "stack" => {
                let mut out = vec![];
                for j in 0..n.args.len() {
                    out.extend_from_slice(get(j));
                }
                out
            }
            "sum" => {
                let a = get(0).clone();
                let mut s = dag.cst(0.0);
                for x in a {
                    s = dag.add(s, x);
                }
                vec![s]
            }
            op => return Err(format!("unknown op '{op}'")),
        };
        if v.len() != sz.max(1) && !(sz == 0 && v.len() == 1) {
            return Err(format!("internal shape error in '{}'", n.op));
        }
        vals.push(v);
    }
    Ok(vals.swap_remove(root))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormKind {
    Bilinear,
    Linear,
    Functional,
    /// values at the quadrature points, one output per component of the
    /// expression (not integrated)
    Pointwise,
}

#[derive(Clone, Copy, Debug)]
pub enum Instr {
    Add(u32, u32, u32),
    Mul(u32, u32, u32),
    Neg(u32, u32),
    Div(u32, u32, u32),
    Pow(u32, u32, u32),
    Func(u32, u8, u32),
}

/// Output coefficient: trial terminal (bilinear), test terminal (bilinear,
/// linear), register holding the coefficient.
#[derive(Clone, Debug)]
pub struct Output {
    pub trial: Option<Term>,
    pub test: Option<Term>,
    pub reg: u32,
}

/// A handwritten element kernel for a predefined form (`skfemx.models`),
/// used instead of the generic tape and grouped contraction when the basis
/// allows it (see `crate::model_kernels`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kernel {
    /// dot(grad u, grad v)
    Laplace,
    /// u v
    Mass,
    /// ddot(grad u, grad v) of vector fields
    VectorLaplace,
    /// 2 mu eps(u) : eps(v) + lambda div u div v
    Elasticity { lambda: f64, mu: f64 },
}

#[derive(Clone, Debug)]
pub struct CompiledForm {
    /// handwritten kernel of a predefined form, if any
    pub kernel: Option<Kernel>,
    pub kind: FormKind,
    pub nregs: usize,
    pub consts: Vec<(u32, f64)>,
    pub terms: Vec<(u32, Term)>,
    pub tape: Vec<Instr>,
    pub outputs: Vec<Output>,
}

impl CompiledForm {
    pub fn uses(&self, pred: impl Fn(&Term) -> bool) -> bool {
        self.terms.iter().any(|(_, t)| pred(t))
    }
    pub fn max_field(&self) -> Option<usize> {
        self.terms
            .iter()
            .filter_map(|(_, t)| match t {
                Term::Field { f, .. } => Some(*f as usize),
                _ => None,
            })
            .max()
    }
    pub fn max_qdata(&self) -> Option<usize> {
        self.terms
            .iter()
            .filter_map(|(_, t)| match t {
                Term::QData { a, .. } => Some(*a as usize),
                _ => None,
            })
            .max()
    }
}

pub fn compile(nodes: &[TNode], root: usize, kind: FormKind) -> Result<CompiledForm, String> {
    let mut dag = Dag::default();
    let s = scalarize(&mut dag, nodes, root)?;
    if kind == FormKind::Pointwise {
        if dag.terms(&s).iter().any(|t| t.is_arg()) {
            return Err("an expression evaluated at quadrature points must not take trial or test functions".into());
        }
        let raw = s.into_iter().map(|id| (None, None, id)).collect();
        return Ok(build_tape(&dag, raw, kind));
    }
    if s.len() != 1 {
        return Err("form must return a scalar (did you forget dot/ddot?)".into());
    }
    let s = s[0];
    let terms = dag.terms(&[s]);
    let trial: Vec<Term> = {
        let mut v: Vec<Term> = terms.iter().copied().filter(|t| t.role() == Some(0)).collect();
        v.sort();
        v
    };
    let test: Vec<Term> = {
        let mut v: Vec<Term> = terms.iter().copied().filter(|t| t.role() == Some(1)).collect();
        v.sort();
        v
    };
    let is_trial = |t: &Term| t.role() == Some(0);
    let is_test = |t: &Term| t.role() == Some(1);
    let is_arg = |t: &Term| t.is_arg();
    let mut raw: Vec<(Option<Term>, Option<Term>, u32)> = vec![];
    match kind {
        FormKind::Bilinear => {
            let z = dag.zero_out(s, &is_trial, &mut HashMap::new());
            if !dag.is_zero(z) {
                return Err("BilinearForm contains terms that do not depend on the trial function".into());
            }
            let z = dag.zero_out(s, &is_test, &mut HashMap::new());
            if !dag.is_zero(z) {
                return Err("BilinearForm contains terms that do not depend on the test function".into());
            }
            for &tb in &test {
                let sb = dag.diff(s, tb, &mut HashMap::new());
                for &ta in &trial {
                    let a = dag.diff(sb, ta, &mut HashMap::new());
                    if dag.is_zero(a) {
                        continue;
                    }
                    if dag.terms(&[a]).iter().any(is_arg) {
                        return Err("form is not bilinear in (u, v)".into());
                    }
                    raw.push((Some(ta), Some(tb), a));
                }
            }
        }
        FormKind::Linear => {
            if !trial.is_empty() {
                return Err("LinearForm must not depend on a trial function".into());
            }
            let z = dag.zero_out(s, &is_test, &mut HashMap::new());
            if !dag.is_zero(z) {
                return Err("LinearForm contains terms that do not depend on the test function".into());
            }
            for &tb in &test {
                let b = dag.diff(s, tb, &mut HashMap::new());
                if dag.is_zero(b) {
                    continue;
                }
                if dag.terms(&[b]).iter().any(is_arg) {
                    return Err("form is not linear in v".into());
                }
                raw.push((None, Some(tb), b));
            }
        }
        FormKind::Functional => {
            if !trial.is_empty() || !test.is_empty() {
                return Err("Functional must not depend on trial or test functions".into());
            }
            raw.push((None, None, s));
        }
        FormKind::Pointwise => unreachable!(),
    }
    Ok(build_tape(&dag, raw, kind))
}

/// Turn a set of output expressions into a register tape.
pub fn build_tape(dag: &Dag, raw: Vec<(Option<Term>, Option<Term>, u32)>, kind: FormKind) -> CompiledForm {
    // collect reachable nodes in topological (= id) order
    let mut reach = HashSet::new();
    let mut stack: Vec<u32> = raw.iter().map(|r| r.2).collect();
    while let Some(id) = stack.pop() {
        if !reach.insert(id) {
            continue;
        }
        match dag.nodes[id as usize] {
            SNode::Add(a, b) | SNode::Mul(a, b) | SNode::Div(a, b) | SNode::Pow(a, b) => {
                stack.push(a);
                stack.push(b)
            }
            SNode::Neg(a) | SNode::Func(_, a) => stack.push(a),
            _ => {}
        }
    }
    let mut ids: Vec<u32> = reach.into_iter().collect();
    ids.sort();
    let reg: HashMap<u32, u32> = ids.iter().enumerate().map(|(i, &id)| (id, i as u32)).collect();
    let mut consts = vec![];
    let mut tterms = vec![];
    let mut tape = vec![];
    for &id in &ids {
        let r = reg[&id];
        match dag.nodes[id as usize] {
            SNode::Const(b) => consts.push((r, f64::from_bits(b))),
            SNode::Term(t) => tterms.push((r, t)),
            SNode::Add(a, b) => tape.push(Instr::Add(r, reg[&a], reg[&b])),
            SNode::Mul(a, b) => tape.push(Instr::Mul(r, reg[&a], reg[&b])),
            SNode::Neg(a) => tape.push(Instr::Neg(r, reg[&a])),
            SNode::Div(a, b) => tape.push(Instr::Div(r, reg[&a], reg[&b])),
            SNode::Pow(a, b) => tape.push(Instr::Pow(r, reg[&a], reg[&b])),
            SNode::Func(f, a) => tape.push(Instr::Func(r, f, reg[&a])),
        }
    }
    let outputs = raw
        .into_iter()
        .map(|(trial, test, id)| Output { trial, test, reg: reg[&id] })
        .collect();
    CompiledForm { kernel: None, kind, nregs: ids.len(), consts, terms: tterms, tape, outputs }
}

impl CompiledForm {
    /// Evaluate the tape on `len` points. `fill_term` writes a terminal's
    /// values into the given slice.
    pub fn eval(&self, len: usize, regs: &mut Vec<f64>, mut fill_term: impl FnMut(&Term, &mut [f64])) {
        regs.clear();
        regs.resize(self.nregs * len, 0.0);
        for &(r, v) in &self.consts {
            regs[r as usize * len..(r as usize + 1) * len].fill(v);
        }
        for (r, t) in &self.terms {
            fill_term(t, &mut regs[*r as usize * len..(*r as usize + 1) * len]);
        }
        for ins in &self.tape {
            match *ins {
                Instr::Add(r, a, b) => binop(regs, len, r, a, b, |x, y| x + y),
                Instr::Mul(r, a, b) => binop(regs, len, r, a, b, |x, y| x * y),
                Instr::Div(r, a, b) => binop(regs, len, r, a, b, |x, y| x / y),
                Instr::Pow(r, a, b) => binop(regs, len, r, a, b, |x, y| x.powf(y)),
                Instr::Neg(r, a) => unop(regs, len, r, a, |x| -x),
                Instr::Func(r, f, a) => unop(regs, len, r, a, |x| apply_func(f, x)),
            }
        }
    }
}

#[inline]
fn binop(regs: &mut [f64], len: usize, r: u32, a: u32, b: u32, f: impl Fn(f64, f64) -> f64) {
    // registers of operands always precede the result
    let (lo, hi) = regs.split_at_mut(r as usize * len);
    let out = &mut hi[..len];
    let xa = &lo[a as usize * len..(a as usize + 1) * len];
    let xb = &lo[b as usize * len..(b as usize + 1) * len];
    for i in 0..len {
        out[i] = f(xa[i], xb[i]);
    }
}

#[inline]
fn unop(regs: &mut [f64], len: usize, r: u32, a: u32, f: impl Fn(f64) -> f64) {
    let (lo, hi) = regs.split_at_mut(r as usize * len);
    let out = &mut hi[..len];
    let xa = &lo[a as usize * len..(a as usize + 1) * len];
    for i in 0..len {
        out[i] = f(xa[i]);
    }
}

/// Compile a nonlinear form. The unknown appears as field 0 (value and
/// derivatives). `hessian = false`: `form(u, v, w)`, linear in the test
/// function; `hessian = true`: an energy `form(u, w)`. Returns the Jacobian
/// (bilinear) and the residual (linear) tapes.
pub fn compile_nonlinear(nodes: &[TNode], root: usize, hessian: bool) -> Result<(CompiledForm, CompiledForm), String> {
    let mut dag = Dag::default();
    let s = scalarize(&mut dag, nodes, root)?;
    if s.len() != 1 {
        return Err("NonlinearForm must return a scalar (did you forget dot/ddot?)".into());
    }
    let s = s[0];
    let is_unknown = |t: &Term| matches!(t, Term::Field { f: 0, .. });
    let is_test = |t: &Term| t.role() == Some(1);
    let as_arg = |t: &Term, role: u8| match *t {
        Term::Field { c, k, d, .. } => Term::Arg { role, c, k, d },
        Term::Arg { c, k, d, .. } => Term::Arg { role, c, k, d },
        _ => unreachable!(),
    };
    let terms = dag.terms(&[s]);
    if terms.iter().any(|t| t.role() == Some(0)) {
        return Err("internal: trial functions in a NonlinearForm".into());
    }
    let mut unknowns: Vec<Term> = terms.iter().copied().filter(|t| is_unknown(t)).collect();
    unknowns.sort();
    // residual coefficients r_a, one per test slot a
    let mut res: Vec<(Term, u32)> = vec![];
    if hessian {
        if terms.iter().any(is_test) {
            return Err("an energy (hessian=True) must not take test functions".into());
        }
        for &t in &unknowns {
            let r = dag.diff(s, t, &mut HashMap::new());
            if !dag.is_zero(r) {
                res.push((as_arg(&t, 1), r));
            }
        }
    } else {
        let z = dag.zero_out(s, &is_test, &mut HashMap::new());
        if !dag.is_zero(z) {
            return Err("NonlinearForm contains terms that do not depend on the test function".into());
        }
        let mut tests: Vec<Term> = terms.iter().copied().filter(|t| is_test(t)).collect();
        tests.sort();
        for &tb in &tests {
            let r = dag.diff(s, tb, &mut HashMap::new());
            if dag.terms(&[r]).iter().any(is_test) {
                return Err("NonlinearForm is not linear in the test function".into());
            }
            if !dag.is_zero(r) {
                res.push((tb, r));
            }
        }
    }
    let mut jac = vec![];
    for &(ta, r) in &res {
        let rt = dag.terms(&[r]);
        for &tu in unknowns.iter().filter(|t| rt.contains(t)) {
            let a = dag.diff(r, tu, &mut HashMap::new());
            if !dag.is_zero(a) {
                jac.push((Some(as_arg(&tu, 0)), Some(ta), a));
            }
        }
    }
    let resout = res.iter().map(|&(ta, r)| (None, Some(ta), r)).collect();
    Ok((build_tape(&dag, jac, FormKind::Bilinear), build_tape(&dag, resout, FormKind::Linear)))
}
