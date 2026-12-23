//! The add-compare-select kernel.
//!
//! State `s` holds the newest `order - 1` message bits, newest in bit 0. States
//! `2 * b` and `2 * b + 1` share the predecessors `b` and `b + states / 2`, so one
//! vector of `b` values updates two vectors of states. The kernel works in order of
//! `b`, and interleaves the results.
//!
//! The branch metric depends only on the code symbol of a transition. The kernel
//! looks symbols up three bits at a time with a byte shuffle over a table of eight
//! 16-bit distances, and adds the groups for higher rates.
//!
//! In a symmetric code, where every polynomial uses both the newest and the oldest
//! bit, the four transitions of a butterfly carry only a symbol and its complement.
//! The distances to those two add up to a constant, so one lookup is enough. All
//! codes in common use are symmetric.
//!
//! The kernel is written once against [`Simd`] and compiled for each instruction
//! set. Every version computes exactly the same metrics and decisions.

use super::Code;
use crate::aligned::AlignedBuf;

/// Code symbol bits covered by one [`Distances`] table.
pub(super) const GROUP_BITS: usize = 3;
/// Groups needed for the highest rate, 1/8.
pub(super) const MAX_GROUPS: usize = 3;

/// Distance from one group of received bits to each value it could have had.
#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
pub(super) struct Distances(pub [u16; 8]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Sse41,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl Backend {
    /// The available backends that can handle `states`, widest first.
    fn available(states: usize) -> impl Iterator<Item = Self> {
        let candidates = [
            #[cfg(target_arch = "x86_64")]
            (
                Self::Avx512,
                32,
                is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("bmi2"),
            ),
            #[cfg(target_arch = "x86_64")]
            (Self::Avx2, 16, is_x86_feature_detected!("avx2")),
            #[cfg(target_arch = "x86_64")]
            (
                Self::Sse41,
                8,
                is_x86_feature_detected!("sse4.1") && is_x86_feature_detected!("ssse3"),
            ),
            #[cfg(target_arch = "aarch64")]
            (Self::Neon, 8, true),
            (Self::Scalar, 0, true),
        ];
        candidates
            .into_iter()
            .filter(move |&(_, lanes, detected)| detected && states >= 2 * lanes)
            .map(|(backend, ..)| backend)
    }
}

/// The trellis of one code, prepared for the selected backend.
// Some fields only serve the SIMD kernels.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
pub(super) struct Acs {
    backend: Backend,
    states: usize,
    groups: usize,
    signed: bool,
    symmetric: bool,
    /// Code symbols of the transitions from low, then high, predecessors.
    symbols: Vec<u8>,
    /// The same symbols as shuffle controls that select 16-bit entries. Indexed by
    /// group, then transition (see [`Transition`]), then predecessor pair.
    shuffles: AlignedBuf<u8>,
}

impl Acs {
    pub(super) fn new(code: &Code, signed: bool) -> Self {
        let backend = Backend::available(code.states()).next().unwrap_or(Backend::Scalar);
        Self::with_backend(code, signed, backend)
    }

    fn with_backend(code: &Code, signed: bool, backend: Backend) -> Self {
        let groups = code.rate.div_ceil(GROUP_BITS);
        let states = code.states();
        let mut shuffles = AlignedBuf::zeroed(groups * code.table.len() * 2);
        for (group, controls) in shuffles.chunks_exact_mut(code.table.len() * 2).enumerate() {
            for (i, control) in controls.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let (transition, pair) = (i / (states / 2), i % (states / 2));
                let register = 2 * pair + transition % 2 + transition / 2 * states;
                let entry = 2 * (code.table[register] >> (group * GROUP_BITS) & 7);
                *control = [entry, entry + 1];
            }
        }
        let ones = u8::MAX >> (8 - code.rate);
        Self {
            backend,
            states,
            groups,
            signed,
            symmetric: code.table[1] == ones && code.table[states] == ones,
            symbols: code.table.clone(),
            shuffles,
        }
    }

    /// Number of [`Distances`] tables per step.
    pub(super) fn groups(&self) -> usize {
        self.groups
    }

    /// Advances `metrics` by `distances.len() / groups` steps and writes one row
    /// of survivor bits per step. `scratch` is overwritten.
    ///
    /// `total` must be the sum of the distances to any symbol and its complement.
    #[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(unused_variables))]
    pub(super) fn run(
        &self,
        metrics: &mut AlignedBuf<u16>,
        scratch: &mut AlignedBuf<u16>,
        distances: &[Distances],
        total: u16,
        rows: &mut [u64],
    ) {
        let steps = distances.len() / self.groups;
        assert_eq!(distances.len(), steps * self.groups);
        assert_eq!(rows.len(), steps * self.states.div_ceil(64));
        assert!(metrics.len() == self.states && scratch.len() == self.states);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let job = Job {
            states: self.states,
            steps,
            signed: self.signed,
            symmetric: self.symmetric,
            total,
            shuffles: self.shuffles.as_ptr(),
            distances: distances.as_ptr(),
            metrics: metrics.as_mut_ptr(),
            scratch: scratch.as_mut_ptr(),
            rows: rows.as_mut_ptr(),
        };
        // SAFETY: `Backend::available` only offers backends that the CPU supports and
        // whose vector pairs fit the state count. The assertions above, together with
        // the size of `shuffles`, establish the buffer sizes that `Job` documents.
        match self.backend {
            Backend::Scalar => self.run_scalar(metrics, scratch, distances, rows),
            #[cfg(target_arch = "x86_64")]
            Backend::Sse41 => unsafe { x86::run_sse41(&job, self.groups) },
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2 => unsafe { x86::run_avx2(&job, self.groups) },
            #[cfg(target_arch = "x86_64")]
            Backend::Avx512 => unsafe { x86::run_avx512(&job, self.groups) },
            #[cfg(target_arch = "aarch64")]
            Backend::Neon => unsafe { neon::run_neon(&job, self.groups) },
        }
    }

    fn run_scalar(
        &self,
        metrics: &mut AlignedBuf<u16>,
        scratch: &mut AlignedBuf<u16>,
        distances: &[Distances],
        rows: &mut [u64],
    ) {
        let half = self.states / 2;
        let (low_symbols, high_symbols) = self.symbols.split_at(self.states);
        let steps = distances.chunks_exact(self.groups);
        for (tables, row) in steps.zip(rows.chunks_exact_mut(self.states.div_ceil(64))) {
            // Flatten the group tables, so that each transition is one lookup.
            let mut flat = [0u16; 256];
            for (symbol, sum) in
                flat[..1 << (self.groups * GROUP_BITS).min(8)].iter_mut().enumerate()
            {
                *sum = tables
                    .iter()
                    .enumerate()
                    .fold(0, |sum, (g, table)| sum + table.0[symbol >> (g * GROUP_BITS) & 7]);
            }
            row.fill(0);
            for (state, next) in scratch.iter_mut().enumerate() {
                let low = metrics[state / 2].wrapping_add(flat[usize::from(low_symbols[state])]);
                let high =
                    metrics[half + state / 2].wrapping_add(flat[usize::from(high_symbols[state])]);
                let best = low.min(high);
                let chose_high = if self.signed { low as i16 > best as i16 } else { low != best };
                *next = best;
                row[state / 64] |= u64::from(chose_high) << (state % 64);
            }
            std::mem::swap(metrics, scratch);
        }
    }

    /// The first state with the lowest metric among every `stride`th state.
    pub(super) fn best_state(&self, metrics: &[u16], stride: usize) -> usize {
        if stride > 1 {
            let live = (0..metrics.len()).step_by(stride);
            return live.min_by_key(|&state| metrics[state]).unwrap_or(0);
        }
        match self.backend {
            // SAFETY: `Backend::available` checked that the CPU supports the backend.
            #[cfg(target_arch = "x86_64")]
            Backend::Avx512 => unsafe { x86::first_min_avx512(metrics) },
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2 => unsafe { x86::first_min_avx2(metrics) },
            #[cfg(target_arch = "x86_64")]
            Backend::Sse41 => unsafe { x86::first_min_sse41(metrics) },
            _ => first_min(metrics),
        }
    }

    /// Subtracts the lowest metric from every metric.
    pub(super) fn renormalise(&self, metrics: &mut [u16], stride: usize) {
        if stride > 1 {
            let min = metrics.iter().step_by(stride).fold(u16::MAX, |min, &metric| min.min(metric));
            metrics.iter_mut().for_each(|metric| *metric = metric.wrapping_sub(min));
            return;
        }
        match self.backend {
            // SAFETY: `Backend::available` checked that the CPU supports the backend.
            #[cfg(target_arch = "x86_64")]
            Backend::Avx512 => unsafe { x86::subtract_min_avx512(metrics) },
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2 => unsafe { x86::subtract_min_avx2(metrics) },
            #[cfg(target_arch = "x86_64")]
            Backend::Sse41 => unsafe { x86::subtract_min_sse41(metrics) },
            _ => subtract_min(metrics),
        }
    }
}

#[inline(always)]
fn subtract_min(metrics: &mut [u16]) {
    let min = metrics.iter().fold(u16::MAX, |min, &metric| min.min(metric));
    metrics.iter_mut().for_each(|metric| *metric = metric.wrapping_sub(min));
}

/// Index of the first minimum. The two passes vectorise; one pass would not.
#[inline(always)]
fn first_min(metrics: &[u16]) -> usize {
    let min = metrics.iter().fold(u16::MAX, |min, &metric| min.min(metric));
    metrics.iter().position(|&metric| metric == min).unwrap_or(0)
}

/// Raw inputs of a SIMD kernel.
///
/// `groups` is the number of distance tables per step. The pointers must be valid
/// for these element counts, and must not overlap:
///
/// - `shuffles`: `groups * 4 * states`, aligned to 64 bytes
/// - `distances`: `groups * steps`
/// - `metrics` and `scratch`: `states`, aligned to 64 bytes
/// - `rows`: `steps * states.div_ceil(64)`
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct Job {
    states: usize,
    steps: usize,
    /// Derive survivor bits from a signed comparison. See `Traceback::Long`.
    signed: bool,
    /// Whether one lookup per butterfly is enough. See the module documentation.
    symmetric: bool,
    /// Distance to a symbol plus distance to its complement.
    total: u16,
    shuffles: *const u8,
    distances: *const Distances,
    metrics: *mut u16,
    scratch: *mut u16,
    rows: *mut u64,
}

/// The transitions into states `2 * b` and `2 * b + 1`. The low predecessor is `b`
/// and the high one is `b + states / 2`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[derive(Clone, Copy)]
enum Transition {
    LowToEven,
    LowToOdd,
    HighToEven,
    HighToOdd,
}

/// A vector of 16-bit lanes. Every method requires the CPU features of the
/// implementing instruction set; loads and stores require aligned pointers.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
trait Simd {
    const LANES: usize;
    type V: Copy;
    /// Survivor bits for two vectors of states.
    type Bits;

    unsafe fn splat(value: u16) -> Self::V;
    unsafe fn load(from: *const u16) -> Self::V;
    unsafe fn store(to: *mut u16, v: Self::V);
    /// Repeats a distance table in every 128-bit lane.
    unsafe fn load_table(from: *const Distances) -> Self::V;
    /// Selects table entries with a vector of shuffle controls.
    unsafe fn lookup(table: Self::V, controls: *const u8) -> Self::V;
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn min(a: Self::V, b: Self::V) -> Self::V;
    /// Alternates the lanes of `even` and `odd`, and returns the lower half first.
    unsafe fn interleave(even: Self::V, odd: Self::V) -> (Self::V, Self::V);
    /// One bit per lane, set where the path from the high predecessor won: where
    /// `min != low`, or `low > min` as signed values if `SIGNED`. The bits of the
    /// even and odd states alternate. Both arguments are `(low, min)`.
    unsafe fn survivors<const SIGNED: bool>(
        even: (Self::V, Self::V),
        odd: (Self::V, Self::V),
    ) -> Self::Bits;
}

/// Picks a monomorphised kernel for the shape of the code. State counts that fit
/// in registers get a version that never spills the metrics to memory.
///
/// # Safety
///
/// `job` must meet the requirements of [`Job`] for `groups`, `job.states` must be
/// a power of two and at least `2 * S::LANES`, and the CPU must support `S`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn dispatch<S: Simd>(job: &Job, groups: usize) {
    // SAFETY: forwarded from the caller.
    unsafe {
        match (groups, job.symmetric) {
            (1, true) => dispatch_sign::<S, 1, true>(job),
            (1, false) => dispatch_sign::<S, 1, false>(job),
            (2, true) => dispatch_sign::<S, 2, true>(job),
            (2, false) => dispatch_sign::<S, 2, false>(job),
            (_, true) => dispatch_sign::<S, MAX_GROUPS, true>(job),
            (_, false) => dispatch_sign::<S, MAX_GROUPS, false>(job),
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn dispatch_sign<S: Simd, const GROUPS: usize, const SYMMETRIC: bool>(job: &Job) {
    // SAFETY: forwarded from the caller.
    unsafe {
        if job.signed {
            dispatch_size::<S, GROUPS, SYMMETRIC, true>(job);
        } else {
            dispatch_size::<S, GROUPS, SYMMETRIC, false>(job);
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn dispatch_size<S: Simd, const GROUPS: usize, const SYMMETRIC: bool, const SIGNED: bool>(
    job: &Job,
) {
    // SAFETY: forwarded from the caller.
    unsafe {
        match job.states / S::LANES {
            2 => run_in_registers::<S, 2, GROUPS, SYMMETRIC, SIGNED>(job),
            4 => run_in_registers::<S, 4, GROUPS, SYMMETRIC, SIGNED>(job),
            8 => run_in_registers::<S, 8, GROUPS, SYMMETRIC, SIGNED>(job),
            _ => run_in_memory::<S, GROUPS, SYMMETRIC, SIGNED>(job),
        }
    }
}

/// Runs a code whose metrics fill `N` vectors, keeping them in local variables.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn run_in_registers<
    S: Simd,
    const N: usize,
    const GROUPS: usize,
    const SYMMETRIC: bool,
    const SIGNED: bool,
>(
    job: &Job,
) {
    // SAFETY: `job.states == N * S::LANES`, so all indices stay within the sizes that
    // `Job` guarantees.
    unsafe {
        let total = S::splat(job.total);
        let mut metrics = [total; N];
        for (i, metric) in metrics.iter_mut().enumerate() {
            *metric = S::load(job.metrics.add(i * S::LANES));
        }
        for step in 0..job.steps {
            let tables = load_tables::<S, GROUPS>(job, step);
            let mut next = metrics;
            for pair in 0..N / 2 {
                let past = (metrics[pair], metrics[pair + N / 2]);
                let (a, b) = butterfly::<S, GROUPS, SYMMETRIC, SIGNED>(
                    job, step, pair, past, &tables, total,
                );
                next[2 * pair] = a;
                next[2 * pair + 1] = b;
            }
            metrics = next;
        }
        for (i, &metric) in metrics.iter().enumerate() {
            S::store(job.metrics.add(i * S::LANES), metric);
        }
    }
}

/// Runs a code of any size, alternating between the two metric buffers.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn run_in_memory<S: Simd, const GROUPS: usize, const SYMMETRIC: bool, const SIGNED: bool>(
    job: &Job,
) {
    // SAFETY: vector indices stay below `states / S::LANES` in both buffers.
    unsafe {
        let total = S::splat(job.total);
        let vectors = job.states / S::LANES;
        let (mut from, mut to) = (job.metrics, job.scratch);
        for step in 0..job.steps {
            let tables = load_tables::<S, GROUPS>(job, step);
            for pair in 0..vectors / 2 {
                let past = (
                    S::load(from.add(pair * S::LANES)),
                    S::load(from.add((pair + vectors / 2) * S::LANES)),
                );
                let (a, b) = butterfly::<S, GROUPS, SYMMETRIC, SIGNED>(
                    job, step, pair, past, &tables, total,
                );
                S::store(to.add(2 * pair * S::LANES), a);
                S::store(to.add((2 * pair + 1) * S::LANES), b);
            }
            std::mem::swap(&mut from, &mut to);
        }
        if from != job.metrics {
            std::ptr::copy_nonoverlapping(from, job.metrics, job.states);
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn load_tables<S: Simd, const GROUPS: usize>(job: &Job, step: usize) -> [S::V; GROUPS] {
    // SAFETY: `step < job.steps`, and there are `GROUPS` tables per step.
    unsafe {
        let mut tables = [S::splat(0); GROUPS];
        for (group, table) in tables.iter_mut().enumerate() {
            *table = S::load_table(job.distances.add(step * GROUPS + group));
        }
        tables
    }
}

/// Updates the two vectors of states whose predecessors are the `pair`th vectors
/// of the lower and upper halves of the metrics.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn butterfly<S: Simd, const GROUPS: usize, const SYMMETRIC: bool, const SIGNED: bool>(
    job: &Job,
    step: usize,
    pair: usize,
    (low, high): (S::V, S::V),
    tables: &[S::V; GROUPS],
    total: S::V,
) -> (S::V, S::V) {
    // SAFETY: `pair < states / LANES / 2`. Shuffle controls take two bytes for each of
    // the `states / 2` pairs of a transition, and survivor bits start on a byte boundary
    // because `LANES >= 8`.
    unsafe {
        let distance = |transition: Transition| {
            let offset = transition as usize * job.states + pair * 2 * S::LANES;
            let mut sum = S::lookup(tables[0], job.shuffles.add(offset));
            let mut group = 1;
            while group < GROUPS {
                let controls = job.shuffles.add(group * 4 * job.states + offset);
                sum = S::add(sum, S::lookup(tables[group], controls));
                group += 1;
            }
            sum
        };
        let low_to_even = distance(Transition::LowToEven);
        let [low_to_odd, high_to_even, high_to_odd] = if SYMMETRIC {
            let complement = S::sub(total, low_to_even);
            [complement, complement, low_to_even]
        } else {
            [
                distance(Transition::LowToOdd),
                distance(Transition::HighToEven),
                distance(Transition::HighToOdd),
            ]
        };
        let (even_low, even_high) = (S::add(low, low_to_even), S::add(high, high_to_even));
        let (odd_low, odd_high) = (S::add(low, low_to_odd), S::add(high, high_to_odd));
        let (even, odd) = (S::min(even_low, even_high), S::min(odd_low, odd_high));

        let row = job.rows.add(step * job.states.div_ceil(64)).cast::<u8>();
        let bits = S::survivors::<SIGNED>((even_low, even), (odd_low, odd));
        // Both SIMD targets are little-endian, so byte offsets match bit offsets.
        row.add(pair * 2 * S::LANES / 8).cast::<S::Bits>().write_unaligned(bits);
        S::interleave(even, odd)
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Distances, Job, Simd, dispatch, first_min, subtract_min};
    use std::arch::x86_64::*;

    struct Sse41;

    impl Simd for Sse41 {
        const LANES: usize = 8;
        type V = __m128i;
        type Bits = u16;

        #[inline(always)]
        unsafe fn splat(value: u16) -> __m128i {
            unsafe { _mm_set1_epi16(value as i16) }
        }
        #[inline(always)]
        unsafe fn load(from: *const u16) -> __m128i {
            unsafe { _mm_load_si128(from.cast()) }
        }
        #[inline(always)]
        unsafe fn store(to: *mut u16, v: __m128i) {
            unsafe { _mm_store_si128(to.cast(), v) }
        }
        #[inline(always)]
        unsafe fn load_table(from: *const Distances) -> __m128i {
            unsafe { _mm_load_si128(from.cast()) }
        }
        #[inline(always)]
        unsafe fn lookup(table: __m128i, controls: *const u8) -> __m128i {
            unsafe { _mm_shuffle_epi8(table, _mm_load_si128(controls.cast())) }
        }
        #[inline(always)]
        unsafe fn add(a: __m128i, b: __m128i) -> __m128i {
            unsafe { _mm_add_epi16(a, b) }
        }
        #[inline(always)]
        unsafe fn sub(a: __m128i, b: __m128i) -> __m128i {
            unsafe { _mm_sub_epi16(a, b) }
        }
        #[inline(always)]
        unsafe fn min(a: __m128i, b: __m128i) -> __m128i {
            unsafe { _mm_min_epu16(a, b) }
        }
        #[inline(always)]
        unsafe fn interleave(even: __m128i, odd: __m128i) -> (__m128i, __m128i) {
            unsafe { (_mm_unpacklo_epi16(even, odd), _mm_unpackhi_epi16(even, odd)) }
        }
        #[inline(always)]
        unsafe fn survivors<const SIGNED: bool>(
            even: (__m128i, __m128i),
            odd: (__m128i, __m128i),
        ) -> u16 {
            unsafe {
                let compare = |(low, min)| {
                    if SIGNED { _mm_cmpgt_epi16(low, min) } else { _mm_cmpeq_epi16(low, min) }
                };
                // Take the low byte of each even lane and the high byte of each odd one.
                let odd_bytes = _mm_set1_epi16(-256);
                let bytes = _mm_blendv_epi8(compare(even), compare(odd), odd_bytes);
                let bits = _mm_movemask_epi8(bytes) as u16;
                if SIGNED { bits } else { !bits }
            }
        }
    }

    struct Avx2;

    impl Simd for Avx2 {
        const LANES: usize = 16;
        type V = __m256i;
        type Bits = u32;

        #[inline(always)]
        unsafe fn splat(value: u16) -> __m256i {
            unsafe { _mm256_set1_epi16(value as i16) }
        }
        #[inline(always)]
        unsafe fn load(from: *const u16) -> __m256i {
            unsafe { _mm256_load_si256(from.cast()) }
        }
        #[inline(always)]
        unsafe fn store(to: *mut u16, v: __m256i) {
            unsafe { _mm256_store_si256(to.cast(), v) }
        }
        #[inline(always)]
        unsafe fn load_table(from: *const Distances) -> __m256i {
            unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(from.cast())) }
        }
        #[inline(always)]
        unsafe fn lookup(table: __m256i, controls: *const u8) -> __m256i {
            unsafe { _mm256_shuffle_epi8(table, _mm256_load_si256(controls.cast())) }
        }
        #[inline(always)]
        unsafe fn add(a: __m256i, b: __m256i) -> __m256i {
            unsafe { _mm256_add_epi16(a, b) }
        }
        #[inline(always)]
        unsafe fn sub(a: __m256i, b: __m256i) -> __m256i {
            unsafe { _mm256_sub_epi16(a, b) }
        }
        #[inline(always)]
        unsafe fn min(a: __m256i, b: __m256i) -> __m256i {
            unsafe { _mm256_min_epu16(a, b) }
        }
        #[inline(always)]
        unsafe fn interleave(even: __m256i, odd: __m256i) -> (__m256i, __m256i) {
            unsafe {
                // Unpacking works within 128-bit halves, so put those in order after.
                let low = _mm256_unpacklo_epi16(even, odd);
                let high = _mm256_unpackhi_epi16(even, odd);
                (
                    _mm256_permute2x128_si256::<0x20>(low, high),
                    _mm256_permute2x128_si256::<0x31>(low, high),
                )
            }
        }
        #[inline(always)]
        unsafe fn survivors<const SIGNED: bool>(
            even: (__m256i, __m256i),
            odd: (__m256i, __m256i),
        ) -> u32 {
            unsafe {
                let compare = |(low, min)| {
                    if SIGNED { _mm256_cmpgt_epi16(low, min) } else { _mm256_cmpeq_epi16(low, min) }
                };
                // Take the low byte of each even lane and the high byte of each odd one.
                let odd_bytes = _mm256_set1_epi16(-256);
                let bytes = _mm256_blendv_epi8(compare(even), compare(odd), odd_bytes);
                let bits = _mm256_movemask_epi8(bytes) as u32;
                if SIGNED { bits } else { !bits }
            }
        }
    }

    struct Avx512;

    impl Simd for Avx512 {
        const LANES: usize = 32;
        type V = __m512i;
        type Bits = u64;

        #[inline(always)]
        unsafe fn splat(value: u16) -> __m512i {
            unsafe { _mm512_set1_epi16(value as i16) }
        }
        #[inline(always)]
        unsafe fn load(from: *const u16) -> __m512i {
            unsafe { _mm512_load_si512(from.cast()) }
        }
        #[inline(always)]
        unsafe fn store(to: *mut u16, v: __m512i) {
            unsafe { _mm512_store_si512(to.cast(), v) }
        }
        #[inline(always)]
        unsafe fn load_table(from: *const Distances) -> __m512i {
            unsafe { _mm512_broadcast_i32x4(_mm_load_si128(from.cast())) }
        }
        #[inline(always)]
        unsafe fn lookup(table: __m512i, controls: *const u8) -> __m512i {
            unsafe { _mm512_shuffle_epi8(table, _mm512_load_si512(controls.cast())) }
        }
        #[inline(always)]
        unsafe fn add(a: __m512i, b: __m512i) -> __m512i {
            unsafe { _mm512_add_epi16(a, b) }
        }
        #[inline(always)]
        unsafe fn sub(a: __m512i, b: __m512i) -> __m512i {
            unsafe { _mm512_sub_epi16(a, b) }
        }
        #[inline(always)]
        unsafe fn min(a: __m512i, b: __m512i) -> __m512i {
            unsafe { _mm512_min_epu16(a, b) }
        }
        #[inline(always)]
        unsafe fn interleave(even: __m512i, odd: __m512i) -> (__m512i, __m512i) {
            const fn alternate(first: u16) -> [u16; 32] {
                let mut index = [0; 32];
                let mut i = 0;
                while i < 32 {
                    // Indices from 32 on select from the second operand.
                    index[i] = first + i as u16 / 2 + i as u16 % 2 * 32;
                    i += 1;
                }
                index
            }
            static LOW: [u16; 32] = alternate(0);
            static HIGH: [u16; 32] = alternate(16);
            unsafe {
                let low = _mm512_loadu_si512((&raw const LOW).cast());
                let high = _mm512_loadu_si512((&raw const HIGH).cast());
                (
                    _mm512_permutex2var_epi16(even, low, odd),
                    _mm512_permutex2var_epi16(even, high, odd),
                )
            }
        }
        #[inline(always)]
        unsafe fn survivors<const SIGNED: bool>(
            even: (__m512i, __m512i),
            odd: (__m512i, __m512i),
        ) -> u64 {
            unsafe {
                let compare = |(low, min)| {
                    u64::from(if SIGNED {
                        _mm512_cmpgt_epi16_mask(low, min)
                    } else {
                        _mm512_cmpneq_epi16_mask(low, min)
                    })
                };
                const EVEN: u64 = 0x5555_5555_5555_5555;
                _pdep_u64(compare(even), EVEN) | _pdep_u64(compare(odd), !EVEN)
            }
        }
    }

    macro_rules! entry_points {
        ($($features:literal, $simd:ty, $run:ident, $first_min:ident, $subtract_min:ident;)*) => {$(
            /// # Safety
            ///
            /// As for [`dispatch`].
            #[target_feature(enable = $features)]
            pub(super) unsafe fn $run(job: &Job, groups: usize) {
                // SAFETY: forwarded from the caller.
                unsafe { dispatch::<$simd>(job, groups) }
            }

            #[target_feature(enable = $features)]
            pub(super) fn $first_min(metrics: &[u16]) -> usize {
                first_min(metrics)
            }

            #[target_feature(enable = $features)]
            pub(super) fn $subtract_min(metrics: &mut [u16]) {
                subtract_min(metrics);
            }
        )*};
    }

    entry_points! {
        "sse4.1,ssse3", Sse41, run_sse41, first_min_sse41, subtract_min_sse41;
        "avx2", Avx2, run_avx2, first_min_avx2, subtract_min_avx2;
        "avx512f,avx512bw,bmi2", Avx512, run_avx512, first_min_avx512, subtract_min_avx512;
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Distances, Job, Simd, dispatch};
    use std::arch::aarch64::*;

    struct Neon;

    impl Simd for Neon {
        const LANES: usize = 8;
        type V = uint16x8_t;
        type Bits = u16;

        #[inline(always)]
        unsafe fn splat(value: u16) -> uint16x8_t {
            unsafe { vdupq_n_u16(value) }
        }
        #[inline(always)]
        unsafe fn load(from: *const u16) -> uint16x8_t {
            unsafe { vld1q_u16(from) }
        }
        #[inline(always)]
        unsafe fn store(to: *mut u16, v: uint16x8_t) {
            unsafe { vst1q_u16(to, v) }
        }
        #[inline(always)]
        unsafe fn load_table(from: *const Distances) -> uint16x8_t {
            unsafe { vld1q_u16(from.cast()) }
        }
        #[inline(always)]
        unsafe fn lookup(table: uint16x8_t, controls: *const u8) -> uint16x8_t {
            unsafe {
                vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(table), vld1q_u8(controls)))
            }
        }
        #[inline(always)]
        unsafe fn add(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t {
            unsafe { vaddq_u16(a, b) }
        }
        #[inline(always)]
        unsafe fn sub(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t {
            unsafe { vsubq_u16(a, b) }
        }
        #[inline(always)]
        unsafe fn min(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t {
            unsafe { vminq_u16(a, b) }
        }
        #[inline(always)]
        unsafe fn interleave(even: uint16x8_t, odd: uint16x8_t) -> (uint16x8_t, uint16x8_t) {
            unsafe { (vzip1q_u16(even, odd), vzip2q_u16(even, odd)) }
        }
        #[inline(always)]
        unsafe fn survivors<const SIGNED: bool>(
            even: (uint16x8_t, uint16x8_t),
            odd: (uint16x8_t, uint16x8_t),
        ) -> u16 {
            const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
            unsafe {
                let won = |(low, min)| {
                    if SIGNED {
                        vcgtq_s16(vreinterpretq_s16_u16(low), vreinterpretq_s16_u16(min))
                    } else {
                        vmvnq_u16(vceqq_u16(low, min))
                    }
                };
                // Take the low byte of each even lane and the high byte of each odd one.
                let bytes = vbslq_u16(vdupq_n_u16(0x00ff), won(even), won(odd));
                let bits = vandq_u8(vreinterpretq_u8_u16(bytes), vld1q_u8(WEIGHTS.as_ptr()));
                u16::from_le_bytes([vaddv_u8(vget_low_u8(bits)), vaddv_u8(vget_high_u8(bits))])
            }
        }
    }

    /// # Safety
    ///
    /// As for [`dispatch`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn run_neon(job: &Job, groups: usize) {
        // SAFETY: forwarded from the caller.
        unsafe { dispatch::<Neon>(job, groups) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every backend must match the scalar kernel on arbitrary metrics, including
    /// ones that wrap.
    #[test]
    fn backends_agree() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for (order, rate, symmetric) in (2..=12)
            .flat_map(|order| (2..=8).map(move |rate| (order, rate)))
            .flat_map(|(order, rate)| [(order, rate, false), (order, rate, true)])
        {
            let mask = (1u32 << rate) - 1;
            let mut table: Vec<u8> =
                (0..1 << order).map(|_| (random() as u32 & mask) as u8).collect();
            // Keep random tables from passing the test for symmetric codes.
            (table[0], table[1]) = (0, 0);
            if symmetric {
                let ends = 1 | 1 << (order - 1);
                for register in 0..table.len() {
                    let flips = (register & ends).count_ones() % 2;
                    table[register] = table[register & !ends] ^ (mask * flips) as u8;
                }
            }
            let code = Code { rate, order, table };
            for signed in [false, true] {
                let reference = Acs::with_backend(&code, signed, Backend::Scalar);
                assert!(reference.symmetric || !symmetric);
                let steps = 5;
                // A table is a sum over bits, so each value and its complement
                // add up to 255 per bit.
                let distances: Vec<_> = (0..steps * reference.groups())
                    .map(|i| {
                        let bits = (rate - i % reference.groups() * GROUP_BITS).min(GROUP_BITS);
                        let soft: [u16; 3] = std::array::from_fn(|_| (random() % 256) as u16);
                        Distances(std::array::from_fn(|value| {
                            (0..bits)
                                .map(|j| if value >> j & 1 == 1 { 255 - soft[j] } else { soft[j] })
                                .sum()
                        }))
                    })
                    .collect();
                let total = 255 * rate as u16;
                // Mix full-range metrics with small ones, where ties are common.
                let range = if random() % 2 == 0 { 1 << 16 } else { 4 };
                let start: Vec<u16> =
                    (0..code.states()).map(|_| (random() % range) as u16).collect();
                let run = |acs: &Acs| {
                    let mut metrics = AlignedBuf::zeroed(code.states());
                    let mut scratch = AlignedBuf::zeroed(code.states());
                    let mut rows = vec![0; steps * code.states().div_ceil(64)];
                    metrics.copy_from_slice(&start);
                    acs.run(&mut metrics, &mut scratch, &distances, total, &mut rows);
                    let best = acs.best_state(&metrics, 1);
                    acs.renormalise(&mut metrics, 1);
                    (metrics.to_vec(), rows, best)
                };
                let expected = run(&reference);
                for backend in Backend::available(code.states()) {
                    let actual = run(&Acs::with_backend(&code, signed, backend));
                    assert!(actual == expected, "{backend:?} order {order} rate {rate}");
                }
            }
        }
    }
}
