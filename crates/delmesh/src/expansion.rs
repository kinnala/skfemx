//! Exact arithmetic on floating-point expansions.
//!
//! An expansion is a sum of doubles that do not overlap, stored in order of
//! increasing magnitude, so its sign is the sign of its last component
//! (Shewchuk 1997, §2). Sums and products of doubles are computed exactly as
//! expansions with the error-free transformations Two-Sum and Two-Product
//! (with Veltkamp/Dekker splitting, so no fused multiply-add is needed and the
//! results are the same on every IEEE 754 platform). Zero components are
//! dropped as they arise.
//!
//! These routines evaluate the predicates exactly when the floating-point
//! filter cannot decide; they favour simplicity over speed. Inputs must be
//! finite and below about 1e150 in magnitude, so that no product overflows.

/// `a + b` exactly: `(sum, error)`.
#[inline]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let bv = x - a;
    let av = x - bv;
    (x, (a - av) + (b - bv))
}

/// `a + b` exactly when `|a| >= |b|`.
#[inline]
fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    (x, b - (x - a))
}

const SPLITTER: f64 = 134_217_729.0; // 2^27 + 1

#[inline]
fn split(a: f64) -> (f64, f64) {
    let c = SPLITTER * a;
    let big = c - a;
    let hi = c - big;
    (hi, a - hi)
}

/// `a * b` exactly: `(product, error)`.
#[inline]
pub fn two_product(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let e1 = x - ah * bh;
    let e2 = e1 - al * bh;
    let e3 = e2 - ah * bl;
    (x, al * bl - e3)
}

/// An exact value: a nonoverlapping sum of doubles, increasing in magnitude.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Expansion(pub Vec<f64>);

impl Expansion {
    pub fn zero() -> Expansion {
        Expansion(Vec::new())
    }

    pub fn from_f64(a: f64) -> Expansion {
        Expansion(if a == 0.0 { vec![] } else { vec![a] })
    }

    /// `a * b`, exactly.
    pub fn product(a: f64, b: f64) -> Expansion {
        let (x, y) = two_product(a, b);
        let mut v = Vec::with_capacity(2);
        if y != 0.0 {
            v.push(y);
        }
        if x != 0.0 {
            v.push(x);
        }
        Expansion(v)
    }

    /// -1, 0 or 1.
    pub fn sign(&self) -> i32 {
        match self.0.last() {
            None => 0,
            Some(&x) if x > 0.0 => 1,
            Some(_) => -1,
        }
    }

    /// The double nearest the value, roughly (the sum of the components).
    pub fn estimate(&self) -> f64 {
        self.0.iter().sum()
    }

    /// `self + b` (Grow-Expansion, zero elimination).
    pub fn add_f64(&self, b: f64) -> Expansion {
        let mut out = Vec::with_capacity(self.0.len() + 1);
        let mut q = b;
        for &e in &self.0 {
            let (s, h) = two_sum(q, e);
            if h != 0.0 {
                out.push(h);
            }
            q = s;
        }
        if q != 0.0 {
            out.push(q);
        }
        Expansion(out)
    }

    /// `self + other` (Expansion-Sum: the other's components grown in).
    pub fn add(&self, other: &Expansion) -> Expansion {
        let (mut acc, small) = if self.0.len() >= other.0.len() { (self.clone(), other) } else { (other.clone(), self) };
        for &f in &small.0 {
            acc = acc.add_f64(f);
        }
        acc
    }

    pub fn neg(&self) -> Expansion {
        Expansion(self.0.iter().map(|x| -x).collect())
    }

    pub fn sub(&self, other: &Expansion) -> Expansion {
        self.add(&other.neg())
    }

    /// `self * b` (Scale-Expansion, zero elimination).
    pub fn scale(&self, b: f64) -> Expansion {
        let mut out = Vec::with_capacity(2 * self.0.len());
        let mut it = self.0.iter();
        let Some(&e0) = it.next() else {
            return Expansion::zero();
        };
        if b == 0.0 {
            return Expansion::zero();
        }
        let (mut q, h) = two_product(e0, b);
        if h != 0.0 {
            out.push(h);
        }
        for &e in it {
            let (p1, p0) = two_product(e, b);
            let (s, h) = two_sum(q, p0);
            if h != 0.0 {
                out.push(h);
            }
            let (s2, h2) = fast_two_sum(p1, s);
            if h2 != 0.0 {
                out.push(h2);
            }
            q = s2;
        }
        if q != 0.0 {
            out.push(q);
        }
        Expansion(out)
    }

    /// `self * other`.
    pub fn mul(&self, other: &Expansion) -> Expansion {
        let (long, short) = if self.0.len() >= other.0.len() { (self, other) } else { (other, self) };
        let mut acc = Expansion::zero();
        for &f in &short.0 {
            acc = acc.add(&long.scale(f));
        }
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact rational check through i128: values that are small integers
    /// times a common power of two.
    fn exact(e: &Expansion) -> i128 {
        e.0.iter().map(|&x| x as i128).sum()
    }

    #[test]
    fn error_free_transformations() {
        let (x, y) = two_sum(1e16, 1.0);
        assert_eq!((x, y), (1e16, 1.0));
        let a = 134_217_729.0f64; // 2^27 + 1
        let (p, e) = two_product(a, a);
        // (2^27+1)^2 = 2^54 + 2^28 + 1: the last bit is the error
        assert_eq!(p + e, p);
        assert_eq!(e, 1.0);
    }

    #[test]
    fn sums_and_products_are_exact() {
        // integers up to 2^60: compare with i128 arithmetic
        let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 20) as i64 - (1 << 43)) as f64
        };
        for _ in 0..200 {
            let (a, b, c, d) = (next(), next(), next(), next());
            let e = Expansion::product(a, b).add(&Expansion::product(c, d)).sub(&Expansion::from_f64(a));
            let want = a as i128 * b as i128 + c as i128 * d as i128 - a as i128;
            assert_eq!(exact(&e), want);
            assert_eq!(e.sign(), want.signum() as i32);
            let m = Expansion::product(a, b).mul(&Expansion::from_f64(c).add_f64(d));
            // a*b*(c+d) may exceed i128 for these sizes: check the sign only
            let sign = (a.signum() * b.signum() * (c + d).signum()) as i32;
            if c + d != 0.0 {
                assert_eq!(m.sign(), sign);
            }
        }
        // cancellation to zero
        let z = Expansion::product(3.0, 1e-20).sub(&Expansion::product(1e-20, 3.0));
        assert_eq!(z.sign(), 0);
        // components are increasing in magnitude and nonoverlapping (here: ordered)
        let e = Expansion::from_f64(1e30).add_f64(1.0).add_f64(1e-30);
        assert_eq!(e.0, vec![1e-30, 1.0, 1e30]);
    }
}

/* ------------------------------------------------------------------------- */
/* The same operations on caller-provided buffers, for the predicates' exact */
/* stage: no allocation. Each returns the length of its output.              */
/* ------------------------------------------------------------------------- */

/// `e + f` into `h` (Shewchuk's Fast-Expansion-Sum with zero elimination;
/// round-to-nearest-even arithmetic, as IEEE 754 defaults to). `h` needs
/// `e.len() + f.len()` places.
pub fn sum_into(e: &[f64], f: &[f64], h: &mut [f64]) -> usize {
    if e.is_empty() {
        h[..f.len()].copy_from_slice(f);
        return f.len();
    }
    if f.is_empty() {
        h[..e.len()].copy_from_slice(e);
        return e.len();
    }
    // merge by increasing magnitude, consuming the two sequences lazily
    let (mut i, mut j) = (0, 0);
    let mut next = || {
        let take_e = j >= f.len() || (i < e.len() && e[i].abs() <= f[j].abs());
        if take_e {
            i += 1;
            e[i - 1]
        } else {
            j += 1;
            f[j - 1]
        }
    };
    let total = e.len() + f.len();
    let g1 = next();
    let g2 = next();
    let (mut q, hh) = fast_two_sum(g2, g1);
    let mut n = 0;
    if hh != 0.0 {
        h[n] = hh;
        n += 1;
    }
    for _ in 2..total {
        let g = next();
        let (s, hh) = two_sum(q, g);
        if hh != 0.0 {
            h[n] = hh;
            n += 1;
        }
        q = s;
    }
    if q != 0.0 || n == 0 {
        h[n] = q;
        n += 1;
    }
    // a lone zero is the empty expansion
    if n == 1 && h[0] == 0.0 {
        0
    } else {
        n
    }
}

/// `e * b` into `h` (`2 e.len()` places).
pub fn scale_into(e: &[f64], b: f64, h: &mut [f64]) -> usize {
    if e.is_empty() || b == 0.0 {
        return 0;
    }
    let mut n = 0;
    let (mut q, hh) = two_product(e[0], b);
    if hh != 0.0 {
        h[n] = hh;
        n += 1;
    }
    for &x in &e[1..] {
        let (p1, p0) = two_product(x, b);
        let (s, hh) = two_sum(q, p0);
        if hh != 0.0 {
            h[n] = hh;
            n += 1;
        }
        let (s2, hh2) = fast_two_sum(p1, s);
        if hh2 != 0.0 {
            h[n] = hh2;
            n += 1;
        }
        q = s2;
    }
    if q != 0.0 {
        h[n] = q;
        n += 1;
    }
    n
}

/// `a * b` as an expansion of at most two components, into `h`.
pub fn product_into(a: f64, b: f64, h: &mut [f64]) -> usize {
    let (x, y) = two_product(a, b);
    let mut n = 0;
    if y != 0.0 {
        h[n] = y;
        n += 1;
    }
    if x != 0.0 {
        h[n] = x;
        n += 1;
    }
    n
}

/// `e * f` into `h` (`2 e.len() f.len()` places), with `t` (as long as `h`)
/// as scratch. `e` has at most 64 components.
pub fn mul_into(e: &[f64], f: &[f64], h: &mut [f64], t: &mut [f64]) -> usize {
    assert!(e.len() <= 64, "mul_into: the first factor is too long");
    let mut s = [0.0; 128];
    let mut n = 0;
    for &b in f {
        let k = scale_into(e, b, &mut s);
        t[..n].copy_from_slice(&h[..n]);
        n = sum_into(&t[..n], &s[..k], h);
    }
    n
}

/// The sign of an expansion in a buffer.
#[inline]
pub fn sign_of(e: &[f64]) -> i32 {
    match e.last() {
        None => 0,
        Some(&x) if x > 0.0 => 1,
        Some(&x) if x < 0.0 => -1,
        Some(_) => 0,
    }
}
