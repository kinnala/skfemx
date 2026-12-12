//! Dense kernels for frontal matrices (column-major, raw pointers so that
//! disjoint blocks of one front can be read and written at the same time).
//!
//! `gemm_sub` computes C -= A * B with A column-major and B given by strides,
//! optionally only the lower triangle of C. It packs A and B and runs a
//! register-blocked microkernel. The generic 4x4 variant is what runs in
//! WebAssembly; on x86-64 an 8x4 variant compiled for AVX2+FMA is selected at
//! runtime.

const KC: usize = 256;
const MC: usize = 96;
const NC: usize = 2048;

#[inline(always)]
unsafe fn micro<const MR: usize, const NR: usize, const FMA: bool>(
    kc: usize,
    a: *const f64,
    b: *const f64,
    c: *mut f64,
    ldc: usize,
    mr: usize,
    nr: usize,
    lower: bool,
    diag: isize,
) {
    let mut acc = [[0.0f64; MR]; NR];
    for p in 0..kc {
        let ap = a.add(p * MR);
        let bp = b.add(p * NR);
        let mut av = [0.0f64; MR];
        for i in 0..MR {
            av[i] = *ap.add(i);
        }
        for j in 0..NR {
            let bj = *bp.add(j);
            for i in 0..MR {
                acc[j][i] = if FMA { av[i].mul_add(bj, acc[j][i]) } else { acc[j][i] + av[i] * bj };
            }
        }
    }
    if mr == MR && nr == NR && !lower {
        for j in 0..NR {
            let cj = c.add(j * ldc);
            for i in 0..MR {
                *cj.add(i) -= acc[j][i];
            }
        }
    } else {
        for j in 0..nr {
            let cj = c.add(j * ldc);
            for i in 0..mr {
                // global (row - col) = diag + i - j; keep the lower triangle
                if !lower || diag + i as isize >= j as isize {
                    *cj.add(i) -= acc[j][i];
                }
            }
        }
    }
}

/// A register-blocked microkernel: C[mr x nr] -= A_panel * B_panel.
trait Kernel {
    const MR: usize;
    const NR: usize;
    unsafe fn run(kc: usize, a: *const f64, b: *const f64, c: *mut f64, ldc: usize, mr: usize, nr: usize, lower: bool, diag: isize);
}

struct Portable<const MR: usize, const NR: usize, const FMA: bool>;
impl<const MR: usize, const NR: usize, const FMA: bool> Kernel for Portable<MR, NR, FMA> {
    const MR: usize = MR;
    const NR: usize = NR;
    #[inline(always)]
    unsafe fn run(kc: usize, a: *const f64, b: *const f64, c: *mut f64, ldc: usize, mr: usize, nr: usize, lower: bool, diag: isize) {
        micro::<MR, NR, FMA>(kc, a, b, c, ldc, mr, nr, lower, diag)
    }
}

/// AVX-512 16x8 microkernel written with intrinsics (16 zmm accumulators).
#[cfg(target_arch = "x86_64")]
struct Avx512;
#[cfg(target_arch = "x86_64")]
impl Kernel for Avx512 {
    const MR: usize = 16;
    const NR: usize = 8;
    #[inline(always)]
    unsafe fn run(kc: usize, a: *const f64, b: *const f64, c: *mut f64, ldc: usize, mr: usize, nr: usize, lower: bool, diag: isize) {
        use core::arch::x86_64::*;
        let mut acc = [[_mm512_setzero_pd(); 2]; 8];
        for p in 0..kc {
            let a0 = _mm512_loadu_pd(a.add(p * 16));
            let a1 = _mm512_loadu_pd(a.add(p * 16 + 8));
            let bp = b.add(p * 8);
            for j in 0..8 {
                let bj = _mm512_set1_pd(*bp.add(j));
                acc[j][0] = _mm512_fmadd_pd(a0, bj, acc[j][0]);
                acc[j][1] = _mm512_fmadd_pd(a1, bj, acc[j][1]);
            }
        }
        if mr == 16 && nr == 8 && !lower {
            for j in 0..8 {
                let cj = c.add(j * ldc);
                _mm512_storeu_pd(cj, _mm512_sub_pd(_mm512_loadu_pd(cj), acc[j][0]));
                _mm512_storeu_pd(cj.add(8), _mm512_sub_pd(_mm512_loadu_pd(cj.add(8)), acc[j][1]));
            }
        } else {
            let mut tmp = [0.0f64; 16];
            for j in 0..nr {
                _mm512_storeu_pd(tmp.as_mut_ptr(), acc[j][0]);
                _mm512_storeu_pd(tmp.as_mut_ptr().add(8), acc[j][1]);
                let cj = c.add(j * ldc);
                for i in 0..mr {
                    if !lower || diag + i as isize >= j as isize {
                        *cj.add(i) -= tmp[i];
                    }
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn gemm_impl<K: Kernel>(
    m: usize,
    n: usize,
    k: usize,
    a: *const f64,
    lda: usize,
    b: *const f64,
    brs: usize,
    bcs: usize,
    c: *mut f64,
    ldc: usize,
    lower: bool,
    apack: &mut Vec<f64>,
    bpack: &mut Vec<f64>,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    // small products: column axpys, no packing
    if m * n * k <= 4096 || k <= 2 {
        for j in 0..n {
            let i0 = if lower { j.min(m) } else { 0 };
            let cj = c.add(j * ldc);
            for p in 0..k {
                let bv = *b.add(p * brs + j * bcs);
                if bv == 0.0 {
                    continue;
                }
                let ap = a.add(p * lda);
                for i in i0..m {
                    *cj.add(i) -= *ap.add(i) * bv;
                }
            }
        }
        return;
    }
    for jc in (0..n).step_by(NC) {
        let nc = NC.min(n - jc);
        let npan = (nc + K::NR - 1) / K::NR;
        for pc in (0..k).step_by(KC) {
            let kc = KC.min(k - pc);
            bpack.clear();
            bpack.resize(npan * kc * K::NR, 0.0);
            for jp in 0..npan {
                let dst = bpack.as_mut_ptr().add(jp * kc * K::NR);
                for p in 0..kc {
                    for jj in 0..K::NR {
                        let j = jp * K::NR + jj;
                        *dst.add(p * K::NR + jj) =
                            if j < nc { *b.add((pc + p) * brs + (jc + j) * bcs) } else { 0.0 };
                    }
                }
            }
            for ic in (0..m).step_by(MC) {
                let mc = MC.min(m - ic);
                if lower && ic + mc <= jc {
                    continue; // block entirely above the diagonal
                }
                let mpan = (mc + K::MR - 1) / K::MR;
                apack.clear();
                apack.resize(mpan * kc * K::MR, 0.0);
                for ip in 0..mpan {
                    let dst = apack.as_mut_ptr().add(ip * kc * K::MR);
                    let rows = K::MR.min(mc - ip * K::MR);
                    for p in 0..kc {
                        let src = a.add((pc + p) * lda + ic + ip * K::MR);
                        for ii in 0..rows {
                            *dst.add(p * K::MR + ii) = *src.add(ii);
                        }
                    }
                }
                for jp in 0..npan {
                    let j0 = jc + jp * K::NR;
                    let nr = K::NR.min(nc - jp * K::NR);
                    for ip in 0..mpan {
                        let i0 = ic + ip * K::MR;
                        let mr = K::MR.min(mc - ip * K::MR);
                        if lower && i0 + mr <= j0 {
                            continue;
                        }
                        let tile_lower = lower && i0 < j0 + nr;
                        K::run(
                            kc,
                            apack.as_ptr().add(ip * kc * K::MR),
                            bpack.as_ptr().add(jp * kc * K::NR),
                            c.add(j0 * ldc + i0),
                            ldc,
                            mr,
                            nr,
                            tile_lower,
                            i0 as isize - j0 as isize,
                        );
                    }
                }
            }
        }
    }
}

/// Reusable packing buffers.
#[derive(Default)]
pub struct Work {
    pub apack: Vec<f64>,
    pub bpack: Vec<f64>,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_avx2(
    m: usize, n: usize, k: usize, a: *const f64, lda: usize, b: *const f64, brs: usize, bcs: usize,
    c: *mut f64, ldc: usize, lower: bool, w: &mut Work,
) {
    gemm_impl::<Portable<8, 4, true>>(m, n, k, a, lda, b, brs, bcs, c, ldc, lower, &mut w.apack, &mut w.bpack)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
unsafe fn gemm_avx512(
    m: usize, n: usize, k: usize, a: *const f64, lda: usize, b: *const f64, brs: usize, bcs: usize,
    c: *mut f64, ldc: usize, lower: bool, w: &mut Work,
) {
    gemm_impl::<Avx512>(m, n, k, a, lda, b, brs, bcs, c, ldc, lower, &mut w.apack, &mut w.bpack)
}

#[cfg(target_arch = "x86_64")]
fn has_avx512() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static S: AtomicU8 = AtomicU8::new(0);
    match S.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let ok = std::env::var("SKFEMX_NO_AVX512").is_err()
                && std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("fma");
            S.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
            ok
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn has_avx2_fma() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static S: AtomicU8 = AtomicU8::new(0);
    match S.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let ok = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
            S.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
            ok
        }
    }
}

/// C (m x n, ldc) -= A (m x k, lda) * B, with B(p, j) = b[p*brs + j*bcs].
/// With `lower`, only entries on or below C's diagonal are written.
///
/// # Safety
/// All pointers must address the stated ranges; C must not overlap A or B.
pub unsafe fn gemm_sub(
    m: usize, n: usize, k: usize, a: *const f64, lda: usize, b: *const f64, brs: usize, bcs: usize,
    c: *mut f64, ldc: usize, lower: bool, w: &mut Work,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            return gemm_avx512(m, n, k, a, lda, b, brs, bcs, c, ldc, lower, w);
        }
        if has_avx2_fma() {
            return gemm_avx2(m, n, k, a, lda, b, brs, bcs, c, ldc, lower, w);
        }
    }
    // aarch64 (Apple Silicon, Graviton): FMA is baseline and NEON has 32 vector
    // registers, so 8x4 with fused multiply-add fits (16 accumulators of 2 lanes)
    #[cfg(target_arch = "aarch64")]
    {
        return gemm_impl::<Portable<8, 4, true>>(m, n, k, a, lda, b, brs, bcs, c, ldc, lower, &mut w.apack, &mut w.bpack);
    }
    #[allow(unreachable_code)]
    gemm_impl::<Portable<4, 4, false>>(m, n, k, a, lda, b, brs, bcs, c, ldc, lower, &mut w.apack, &mut w.bpack)
}

/// out (m x n, row-major) = A (m x k, row stride `lda`) * B (k x n,
/// row-major), for the small dense products of element-matrix assembly.
///
/// Every entry is summed over k in increasing order starting from zero,
/// whatever the blocking or instruction set, and no fused multiply-add is
/// used, so the result is the same on every target (x86-64 with or without
/// AVX2, aarch64, WebAssembly).
pub fn gemm_small(m: usize, n: usize, k: usize, a: &[f64], lda: usize, b: &[f64], out: &mut [f64]) {
    assert!(out.len() >= m * n && b.len() >= k * n && (m == 0 || a.len() >= (m - 1) * lda + k));
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { gemm_small_avx2(m, n, k, a.as_ptr(), lda, b.as_ptr(), out.as_mut_ptr()) };
        }
    }
    unsafe { gemm_small_impl(m, n, k, a.as_ptr(), lda, b.as_ptr(), out.as_mut_ptr()) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemm_small_avx2(m: usize, n: usize, k: usize, a: *const f64, lda: usize, b: *const f64, out: *mut f64) {
    gemm_small_impl(m, n, k, a, lda, b, out)
}

#[inline(always)]
unsafe fn small_tile<const MR: usize, const NR: usize>(k: usize, a: *const f64, lda: usize, b: *const f64, ldb: usize, out: *mut f64) {
    let mut acc = [[0.0f64; NR]; MR];
    for p in 0..k {
        let bp = b.add(p * ldb);
        let mut bv = [0.0f64; NR];
        for jj in 0..NR {
            bv[jj] = *bp.add(jj);
        }
        for ii in 0..MR {
            let av = *a.add(ii * lda + p);
            for jj in 0..NR {
                acc[ii][jj] += av * bv[jj];
            }
        }
    }
    for ii in 0..MR {
        for jj in 0..NR {
            *out.add(ii * ldb + jj) = acc[ii][jj];
        }
    }
}

#[inline(always)]
unsafe fn small_rows<const MR: usize>(n: usize, k: usize, a: *const f64, lda: usize, b: *const f64, out: *mut f64) {
    let mut j = 0;
    while j + 8 <= n {
        small_tile::<MR, 8>(k, a, lda, b.add(j), n, out.add(j));
        j += 8;
    }
    if j + 4 <= n {
        small_tile::<MR, 4>(k, a, lda, b.add(j), n, out.add(j));
        j += 4;
    }
    if j + 2 <= n {
        small_tile::<MR, 2>(k, a, lda, b.add(j), n, out.add(j));
        j += 2;
    }
    if j < n {
        small_tile::<MR, 1>(k, a, lda, b.add(j), n, out.add(j));
    }
}

#[inline(always)]
unsafe fn gemm_small_impl(m: usize, n: usize, k: usize, a: *const f64, lda: usize, b: *const f64, out: *mut f64) {
    let mut i = 0;
    while i + 4 <= m {
        small_rows::<4>(n, k, a.add(i * lda), lda, b, out.add(i * n));
        i += 4;
    }
    match m - i {
        3 => small_rows::<3>(n, k, a.add(i * lda), lda, b, out.add(i * n)),
        2 => small_rows::<2>(n, k, a.add(i * lda), lda, b, out.add(i * n)),
        1 => small_rows::<1>(n, k, a.add(i * lda), lda, b, out.add(i * n)),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    /// gemm_small sums every entry over k in order, like the naive triple
    /// loop, so the results agree bitwise for every shape (tile remainders).
    #[test]
    fn gemm_small_matches_naive_bitwise() {
        for m in 1..11 {
            for n in 1..19 {
                for &k in &[1usize, 3, 11, 33] {
                    let lda = k + 3;
                    let a: Vec<f64> = (0..m * lda).map(|i| ((i * 7 + 3) as f64).sin()).collect();
                    let b: Vec<f64> = (0..k * n).map(|i| ((i * 5 + 1) as f64).cos()).collect();
                    let mut o = vec![f64::NAN; m * n];
                    super::gemm_small(m, n, k, &a, lda, &b, &mut o);
                    for i in 0..m {
                        for j in 0..n {
                            let mut acc = 0.0;
                            for p in 0..k {
                                acc += a[i * lda + p] * b[p * n + j];
                            }
                            assert_eq!(o[i * n + j].to_bits(), acc.to_bits(), "{m}x{n}x{k} ({i},{j})");
                        }
                    }
                }
            }
        }
    }
}
