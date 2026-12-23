//! Linear combinations of rows of field elements.
//!
//! Encoding, syndromes, the Berlekamp-Massey updates, and polynomial evaluation
//! at every field element all reduce to `out ^= Σ coefficients[i] * rows[i]`. A
//! fixed multiplier acts on a byte as an 8×8 bit matrix, which GFNI applies in one
//! instruction. Without GFNI, the products of each nibble come from byte shuffles.

use super::field::Field;

/// Rows are padded to a multiple of this many bytes.
const ROW_ALIGN: usize = 32;

/// The storage size of a row of `len` elements.
pub(super) fn padded(len: usize) -> usize {
    len.next_multiple_of(ROW_ALIGN)
}

/// A row on the stack, aligned for vector loads.
#[repr(C, align(64))]
pub(super) struct Block<const N: usize>(pub [u8; N]);

impl<const N: usize> Block<N> {
    pub(super) fn zeroed() -> Self {
        Self([0; N])
    }
}

/// Products of one multiplier with every low nibble, then every high nibble.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Nibbles([u8; 32]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Ssse3,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    GfniAvx2,
    #[cfg(target_arch = "x86_64")]
    GfniAvx512,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl Backend {
    /// The backends that this CPU supports, fastest first.
    fn available() -> impl Iterator<Item = Self> {
        #[cfg(target_arch = "x86_64")]
        let avx2 = is_x86_feature_detected!("avx2");
        #[cfg(target_arch = "x86_64")]
        let gfni = is_x86_feature_detected!("gfni") && avx2;
        let candidates = [
            #[cfg(target_arch = "x86_64")]
            (
                Self::GfniAvx512,
                gfni && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw"),
            ),
            #[cfg(target_arch = "x86_64")]
            (Self::GfniAvx2, gfni),
            #[cfg(target_arch = "x86_64")]
            (Self::Avx2, avx2),
            #[cfg(target_arch = "x86_64")]
            (Self::Ssse3, is_x86_feature_detected!("ssse3")),
            #[cfg(target_arch = "aarch64")]
            (Self::Neon, true),
            (Self::Scalar, true),
        ];
        candidates.into_iter().filter(|&(_, detected)| detected).map(|(backend, _)| backend)
    }
}

/// Multiplication tables for one field.
pub(super) struct Combiner {
    backend: Backend,
    nibbles: Box<[Nibbles; 256]>,
    /// Multiplication by each element, as a `gf2p8affineqb` matrix.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    matrices: Box<[u64; 256]>,
}

impl Combiner {
    pub(super) fn new(field: &Field) -> Self {
        Self::with_backend(field, Backend::available().next().unwrap_or(Backend::Scalar))
    }

    fn with_backend(field: &Field, backend: Backend) -> Self {
        let mut nibbles = Box::new([Nibbles([0; 32]); 256]);
        let mut matrices = Box::new([0; 256]);
        for factor in 0..=255u8 {
            let products = &mut nibbles[usize::from(factor)].0;
            for nibble in 0..16 {
                products[usize::from(nibble)] = field.mul(factor, nibble);
                products[usize::from(nibble) + 16] = field.mul(factor, nibble << 4);
            }
            // The matrix row that produces output bit `i` is byte `7 - i`. Its bit `j`
            // says whether input bit `j` contributes.
            matrices[usize::from(factor)] = (0..8).fold(0, |matrix, j| {
                let product = field.mul(factor, 1 << j);
                (0..8).fold(matrix, |matrix, i| {
                    matrix | u64::from(product >> i & 1) << (8 * (7 - i) + j)
                })
            });
        }
        Self { backend, nibbles, matrices }
    }

    /// Computes `out ^= Σ coefficients[i] * rows[i]`, where each row is
    /// `out.len()` bytes. `out.len()` must be a multiple of 32.
    #[inline]
    pub(super) fn combine(&self, out: &mut [u8], rows: &[u8], coefficients: &[u8]) {
        let width = out.len();
        assert!(width.is_multiple_of(ROW_ALIGN));
        assert!(rows.len() >= width * coefficients.len());
        // SAFETY: `Backend::available` only offers backends that the CPU supports, and
        // the assertions above are the requirements of `combine_columns`.
        match self.backend {
            Backend::Scalar => {
                for (&factor, row) in coefficients.iter().zip(rows.chunks_exact(width.max(1))) {
                    let products = &self.nibbles[usize::from(factor)].0;
                    for (out, &element) in out.iter_mut().zip(row) {
                        *out ^= products[usize::from(element & 15)]
                            ^ products[usize::from(element >> 4) + 16];
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            Backend::Ssse3 => unsafe { x86::ssse3(self, out, rows, coefficients) },
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2 => unsafe { x86::avx2(self, out, rows, coefficients) },
            #[cfg(target_arch = "x86_64")]
            Backend::GfniAvx2 => unsafe { x86::gfni_avx2(self, out, rows, coefficients) },
            #[cfg(target_arch = "x86_64")]
            Backend::GfniAvx512 => unsafe { x86::gfni_avx512(self, out, rows, coefficients) },
            #[cfg(target_arch = "aarch64")]
            Backend::Neon => unsafe { neon::neon(self, out, rows, coefficients) },
        }
    }
}

/// A vector of field elements. Every method requires the CPU features of the
/// implementing instruction set.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
trait Simd {
    const BYTES: usize;
    type V: Copy;
    /// A multiplier, ready to apply to vectors.
    type Factor: Copy;

    unsafe fn load(from: *const u8) -> Self::V;
    unsafe fn store(to: *mut u8, v: Self::V);
    unsafe fn factor(combiner: &Combiner, factor: u8) -> Self::Factor;
    /// `sum ^ factor * v`
    unsafe fn mul_add(sum: Self::V, factor: Self::Factor, v: Self::V) -> Self::V;
}

/// Accumulates up to four vector columns at a time, so that each multiplier is
/// loaded once per group and sums stay in registers.
///
/// # Safety
///
/// `out.len()` must be a multiple of `S::BYTES`, `rows` must hold `out.len()`
/// bytes per coefficient, and the CPU must support `S`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn combine_columns<S: Simd>(
    combiner: &Combiner,
    out: &mut [u8],
    rows: &[u8],
    coefficients: &[u8],
) {
    #[inline(always)]
    unsafe fn columns<S: Simd, const N: usize>(
        combiner: &Combiner,
        out: *mut u8,
        rows: *const u8,
        width: usize,
        coefficients: &[u8],
    ) {
        // SAFETY: the caller passes pointers with `N` vectors in bounds in every row.
        unsafe {
            let mut sums = [S::load(out); N];
            for (i, sum) in sums.iter_mut().enumerate() {
                *sum = S::load(out.add(i * S::BYTES));
            }
            let mut row = rows;
            for &coefficient in coefficients {
                let factor = S::factor(combiner, coefficient);
                for (i, sum) in sums.iter_mut().enumerate() {
                    *sum = S::mul_add(*sum, factor, S::load(row.add(i * S::BYTES)));
                }
                // The last step may leave the allocation, so it must not be `add`.
                row = row.wrapping_add(width);
            }
            for (i, &sum) in sums.iter().enumerate() {
                S::store(out.add(i * S::BYTES), sum);
            }
        }
    }

    let width = out.len();
    let mut start = 0;
    while start < width {
        let count = (width - start) / S::BYTES;
        // SAFETY: `start + count * S::BYTES <= width`, and `rows` holds full rows.
        unsafe {
            let (out, rows) = (out.as_mut_ptr().add(start), rows.as_ptr().wrapping_add(start));
            // Not a function pointer: calls through one are not inlined, and then neither
            // are the intrinsics.
            match count {
                1 => columns::<S, 1>(combiner, out, rows, width, coefficients),
                2 | 3 => columns::<S, 2>(combiner, out, rows, width, coefficients),
                _ => columns::<S, 4>(combiner, out, rows, width, coefficients),
            }
        }
        start += S::BYTES * if count >= 4 { 4 } else { count.min(2) };
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Combiner, Simd, combine_columns};
    use std::arch::x86_64::*;

    struct Ssse3;

    impl Simd for Ssse3 {
        const BYTES: usize = 16;
        type V = __m128i;
        type Factor = (__m128i, __m128i);

        #[inline(always)]
        unsafe fn load(from: *const u8) -> __m128i {
            unsafe { _mm_loadu_si128(from.cast()) }
        }
        #[inline(always)]
        unsafe fn store(to: *mut u8, v: __m128i) {
            unsafe { _mm_storeu_si128(to.cast(), v) }
        }
        #[inline(always)]
        unsafe fn factor(combiner: &Combiner, factor: u8) -> (__m128i, __m128i) {
            let table = combiner.nibbles[usize::from(factor)].0.as_ptr();
            unsafe { (_mm_load_si128(table.cast()), _mm_load_si128(table.add(16).cast())) }
        }
        #[inline(always)]
        unsafe fn mul_add(sum: __m128i, factor: (__m128i, __m128i), v: __m128i) -> __m128i {
            unsafe {
                let mask = _mm_set1_epi8(15);
                let low = _mm_and_si128(v, mask);
                let high = _mm_and_si128(_mm_srli_epi16::<4>(v), mask);
                let sum = _mm_xor_si128(sum, _mm_shuffle_epi8(factor.0, low));
                _mm_xor_si128(sum, _mm_shuffle_epi8(factor.1, high))
            }
        }
    }

    struct Avx2;

    impl Simd for Avx2 {
        const BYTES: usize = 32;
        type V = __m256i;
        type Factor = (__m256i, __m256i);

        #[inline(always)]
        unsafe fn load(from: *const u8) -> __m256i {
            unsafe { _mm256_loadu_si256(from.cast()) }
        }
        #[inline(always)]
        unsafe fn store(to: *mut u8, v: __m256i) {
            unsafe { _mm256_storeu_si256(to.cast(), v) }
        }
        #[inline(always)]
        unsafe fn factor(combiner: &Combiner, factor: u8) -> (__m256i, __m256i) {
            unsafe {
                let (low, high) = Ssse3::factor(combiner, factor);
                (_mm256_broadcastsi128_si256(low), _mm256_broadcastsi128_si256(high))
            }
        }
        #[inline(always)]
        unsafe fn mul_add(sum: __m256i, factor: (__m256i, __m256i), v: __m256i) -> __m256i {
            unsafe {
                let mask = _mm256_set1_epi8(15);
                let low = _mm256_and_si256(v, mask);
                let high = _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask);
                let sum = _mm256_xor_si256(sum, _mm256_shuffle_epi8(factor.0, low));
                _mm256_xor_si256(sum, _mm256_shuffle_epi8(factor.1, high))
            }
        }
    }

    struct GfniAvx2;

    impl Simd for GfniAvx2 {
        const BYTES: usize = 32;
        type V = __m256i;
        type Factor = __m256i;

        #[inline(always)]
        unsafe fn load(from: *const u8) -> __m256i {
            unsafe { _mm256_loadu_si256(from.cast()) }
        }
        #[inline(always)]
        unsafe fn store(to: *mut u8, v: __m256i) {
            unsafe { _mm256_storeu_si256(to.cast(), v) }
        }
        #[inline(always)]
        unsafe fn factor(combiner: &Combiner, factor: u8) -> __m256i {
            unsafe { _mm256_set1_epi64x(combiner.matrices[usize::from(factor)] as i64) }
        }
        #[inline(always)]
        unsafe fn mul_add(sum: __m256i, factor: __m256i, v: __m256i) -> __m256i {
            unsafe { _mm256_xor_si256(sum, _mm256_gf2p8affine_epi64_epi8::<0>(v, factor)) }
        }
    }

    struct GfniAvx512;

    impl Simd for GfniAvx512 {
        const BYTES: usize = 64;
        type V = __m512i;
        type Factor = __m512i;

        #[inline(always)]
        unsafe fn load(from: *const u8) -> __m512i {
            unsafe { _mm512_loadu_si512(from.cast()) }
        }
        #[inline(always)]
        unsafe fn store(to: *mut u8, v: __m512i) {
            unsafe { _mm512_storeu_si512(to.cast(), v) }
        }
        #[inline(always)]
        unsafe fn factor(combiner: &Combiner, factor: u8) -> __m512i {
            unsafe { _mm512_set1_epi64(combiner.matrices[usize::from(factor)] as i64) }
        }
        #[inline(always)]
        unsafe fn mul_add(sum: __m512i, factor: __m512i, v: __m512i) -> __m512i {
            unsafe { _mm512_xor_si512(sum, _mm512_gf2p8affine_epi64_epi8::<0>(v, factor)) }
        }
    }

    macro_rules! entry_points {
        ($($features:literal, $simd:ty, $name:ident;)*) => {$(
            /// # Safety
            ///
            /// As for [`combine_columns`], with 32-byte vectors at most.
            #[target_feature(enable = $features)]
            pub(super) unsafe fn $name(
                combiner: &Combiner,
                out: &mut [u8],
                rows: &[u8],
                coefficients: &[u8],
            ) {
                // SAFETY: forwarded from the caller.
                unsafe { combine_columns::<$simd>(combiner, out, rows, coefficients) }
            }
        )*};
    }

    entry_points! {
        "ssse3", Ssse3, ssse3;
        "avx2", Avx2, avx2;
        "avx2,gfni", GfniAvx2, gfni_avx2;
    }

    /// # Safety
    ///
    /// As for [`combine_columns`], but `out.len()` only needs to be a multiple of 32.
    #[target_feature(enable = "avx2,avx512f,avx512bw,gfni")]
    pub(super) unsafe fn gfni_avx512(
        combiner: &Combiner,
        out: &mut [u8],
        rows: &[u8],
        coefficients: &[u8],
    ) {
        // SAFETY: forwarded from the caller; the width decides which vectors fit.
        unsafe {
            if out.len().is_multiple_of(GfniAvx512::BYTES) {
                combine_columns::<GfniAvx512>(combiner, out, rows, coefficients);
            } else {
                combine_columns::<GfniAvx2>(combiner, out, rows, coefficients);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Combiner, Simd, combine_columns};
    use std::arch::aarch64::*;

    struct Neon;

    impl Simd for Neon {
        const BYTES: usize = 16;
        type V = uint8x16_t;
        type Factor = (uint8x16_t, uint8x16_t);

        #[inline(always)]
        unsafe fn load(from: *const u8) -> uint8x16_t {
            unsafe { vld1q_u8(from) }
        }
        #[inline(always)]
        unsafe fn store(to: *mut u8, v: uint8x16_t) {
            unsafe { vst1q_u8(to, v) }
        }
        #[inline(always)]
        unsafe fn factor(combiner: &Combiner, factor: u8) -> (uint8x16_t, uint8x16_t) {
            let table = combiner.nibbles[usize::from(factor)].0.as_ptr();
            unsafe { (vld1q_u8(table), vld1q_u8(table.add(16))) }
        }
        #[inline(always)]
        unsafe fn mul_add(
            sum: uint8x16_t,
            factor: (uint8x16_t, uint8x16_t),
            v: uint8x16_t,
        ) -> uint8x16_t {
            unsafe {
                let low = vandq_u8(v, vdupq_n_u8(15));
                let sum = veorq_u8(sum, vqtbl1q_u8(factor.0, low));
                veorq_u8(sum, vqtbl1q_u8(factor.1, vshrq_n_u8::<4>(v)))
            }
        }
    }

    /// # Safety
    ///
    /// As for [`combine_columns`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon(
        combiner: &Combiner,
        out: &mut [u8],
        rows: &[u8],
        coefficients: &[u8],
    ) {
        // SAFETY: forwarded from the caller.
        unsafe { combine_columns::<Neon>(combiner, out, rows, coefficients) }
    }
}

#[cfg(test)]
mod tests {
    use super::super::PRIMITIVE_POLYNOMIALS;
    use super::*;

    #[test]
    fn backends_match_field_arithmetic() {
        // A row with every element, repeated to the widest row in use.
        let rows: Vec<u8> = (0..256 * 5).map(|i| (i * 7 + i / 256) as u8).collect();
        for polynomial in PRIMITIVE_POLYNOMIALS {
            let field = Field::new(polynomial).unwrap();
            for backend in Backend::available() {
                let combiner = Combiner::with_backend(&field, backend);
                for factor in 0..=255 {
                    let mut out = [0x5a; 256];
                    combiner.combine(&mut out, &rows[..256], &[factor]);
                    for (out, &element) in out.iter().zip(&rows) {
                        let expected = 0x5a ^ field.mul(factor, element);
                        assert_eq!(*out, expected, "{backend:?} {polynomial:#x} {factor}");
                    }
                }
                for width in (0..=256).step_by(ROW_ALIGN) {
                    let coefficients = [3, 0, 255, 1, 142];
                    let mut out = vec![0; width];
                    combiner.combine(&mut out, &rows[..5 * width], &coefficients);
                    for (i, &out) in out.iter().enumerate() {
                        let expected = (0..5).fold(0, |sum, row| {
                            sum ^ field.mul(coefficients[row], rows[row * width + i])
                        });
                        assert_eq!(out, expected, "{backend:?} {polynomial:#x} width {width}");
                    }
                }
            }
        }
    }
}
