//! Insertion order: biased randomized insertion order (BRIO; Amenta, Choi
//! and Rote 2003) with each round sorted along a Hilbert curve.
//!
//! The Hilbert key is Skilling's transposition of the coordinates
//! (*Programming the Hilbert curve*, AIP Conference Proceedings 707, 2004),
//! 21 bits per axis. The randomness comes from a fixed-seed xorshift
//! generator, so the order is the same on every run.

/// A small deterministic generator (xorshift64*).
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

const BITS: u32 = 21;

/// The Hilbert index of a point with integer coordinates below 2^21.
pub fn hilbert_key(mut x: [u32; 3]) -> u64 {
    let m = 1u32 << (BITS - 1);
    // inverse undo of excess work
    let mut q = m;
    while q > 1 {
        let p = q - 1;
        for i in 0..3 {
            if x[i] & q != 0 {
                x[0] ^= p;
            } else {
                let t = (x[0] ^ x[i]) & p;
                x[0] ^= t;
                x[i] ^= t;
            }
        }
        q >>= 1;
    }
    // Gray encode
    for i in 1..3 {
        x[i] ^= x[i - 1];
    }
    let mut t = 0;
    let mut q = m;
    while q > 1 {
        if x[2] & q != 0 {
            t ^= q - 1;
        }
        q >>= 1;
    }
    for v in &mut x {
        *v ^= t;
    }
    // interleave the transposed bits, most significant first
    let mut key = 0u64;
    for b in (0..BITS).rev() {
        for v in &x {
            key = (key << 1) | ((v >> b) & 1) as u64;
        }
    }
    key
}

/// The BRIO order of `points`: rounds of geometrically growing size, the
/// last holding about half of the points, each along the Hilbert curve.
pub fn brio_order(points: &[[f64; 3]], rng: &mut Rng) -> Vec<usize> {
    let n = points.len();
    if n == 0 {
        return vec![];
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in points {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let span = (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max).max(f64::MIN_POSITIVE);
    let scale = ((1u32 << BITS) - 1) as f64 / span;
    let rounds = (usize::BITS - n.leading_zeros()) as u64; // about log2 n
    let mut keyed: Vec<(u64, u64, usize)> = points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let c = [0, 1, 2].map(|k| (((p[k] - lo[k]) * scale) as u32).min((1 << BITS) - 1));
            // P(z >= k) = 2^-k: round = rounds - z, the last round holds half
            let z = rng.next_u64().trailing_zeros() as u64;
            (rounds.saturating_sub(z), hilbert_key(c), i)
        })
        .collect();
    keyed.sort_unstable();
    keyed.into_iter().map(|(_, _, i)| i).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hilbert_curve_is_continuous() {
        // on a 4x4x4 grid scaled to the top bits, consecutive keys are neighbours
        let shift = BITS - 2;
        let mut cells: Vec<(u64, [u32; 3])> = Vec::new();
        for x in 0..4u32 {
            for y in 0..4u32 {
                for z in 0..4u32 {
                    cells.push((hilbert_key([x << shift, y << shift, z << shift]), [x, y, z]));
                }
            }
        }
        cells.sort();
        for w in cells.windows(2) {
            let d: u32 = (0..3).map(|k| w[0].1[k].abs_diff(w[1].1[k])).sum();
            assert_eq!(d, 1, "{:?} -> {:?}", w[0].1, w[1].1);
        }
    }

    #[test]
    fn brio_is_a_permutation_and_deterministic() {
        let mut rng = Rng::new(1);
        let pts: Vec<[f64; 3]> = (0..1000).map(|_| [0, 1, 2].map(|_| (rng.next_u64() % 1000) as f64)).collect();
        let a = brio_order(&pts, &mut Rng::new(42));
        let b = brio_order(&pts, &mut Rng::new(42));
        assert_eq!(a, b);
        let mut s = a.clone();
        s.sort();
        assert_eq!(s, (0..1000).collect::<Vec<_>>());
    }
}
