use super::acs::{Acs, Distances, GROUP_BITS, MAX_GROUPS};
use super::history::{BitSink, History};
use super::{Code, Traceback};
use crate::aligned::AlignedBuf;

/// Received symbols, either packed hard bits or one soft byte per bit.
#[derive(Clone, Copy)]
enum Symbols<'a> {
    Hard(&'a [u8]),
    Soft(&'a [u8]),
}

impl Symbols<'_> {
    /// The distance between a certain zero and a certain one.
    fn bit_distance(self) -> u16 {
        match self {
            Self::Hard(_) => 1,
            Self::Soft(_) => 255,
        }
    }
}

/// Viterbi decoder state and working memory.
pub(super) struct Decoder {
    rate: usize,
    order: usize,
    table: Vec<u8>,
    acs: Acs,
    /// Path metric of every state, and the buffer for the next step.
    metrics: AlignedBuf<u16>,
    next: AlignedBuf<u16>,
    history: History,
    /// Steps that a traceback leaves undecoded, for the paths to merge in.
    keep: usize,
    /// Steps between renormalisations, chosen so that metrics fit 16 bits.
    renormalise_every: usize,
    /// Carries over between blocks, as in the C library.
    since_renormalise: usize,
    distances: Vec<Distances>,
}

impl Decoder {
    pub(super) fn new(code: &Code, traceback: Traceback) -> Self {
        let (decode_factor, metric_max) = match traceback {
            Traceback::Short => (15, usize::from(u16::MAX)),
            Traceback::Long => (100, usize::from(u16::MAX / 2)),
        };
        let states = code.states();
        let renormalise_every = metric_max / (code.rate * 255);
        let groups = code.rate.div_ceil(GROUP_BITS);
        let keep = 5 * code.order;
        Self {
            rate: code.rate,
            order: code.order,
            table: code.table.clone(),
            acs: Acs::new(code, traceback == Traceback::Long),
            metrics: AlignedBuf::zeroed(states),
            next: AlignedBuf::zeroed(states),
            history: History::new(states, keep + decode_factor * code.order),
            keep,
            renormalise_every,
            since_renormalise: 0,
            distances: vec![Distances::default(); renormalise_every * groups],
        }
    }

    /// `encoded` must hold `symbols * rate` bits and `msg` must have the
    /// decoded length.
    pub(super) fn decode_hard(&mut self, encoded: &[u8], symbols: usize, msg: &mut [u8]) {
        self.decode(Symbols::Hard(encoded), symbols, msg);
    }

    /// `msg` must have the decoded length.
    pub(super) fn decode_soft(&mut self, soft: &[u8], msg: &mut [u8]) {
        self.decode(Symbols::Soft(soft), soft.len() / self.rate, msg);
    }

    fn decode(&mut self, symbols: Symbols<'_>, count: usize, msg: &mut [u8]) {
        let mut out = BitSink::new(msg);
        self.history.reset();
        // The encoder starts and ends in state zero, so the first and last
        // `order - 1` steps only involve some of the states. Blocks shorter than
        // both use the overlapping steps twice, as the C library does.
        let warmup = self.order - 1;
        let tail = count - warmup;
        self.warm_up(symbols, warmup);
        self.run(symbols, warmup, tail, &mut out);
        self.wind_down(symbols, tail, count, &mut out);
        self.history.traceback(0, 0, &mut out);
    }

    /// Opening steps: every state so far has exactly one predecessor.
    fn warm_up(&mut self, symbols: Symbols<'_>, steps: usize) {
        // The C library loses the distances of the very first symbol, because its
        // buffer swap returns the zeroed buffer once more after a reset. Counting them
        // would be better, but would change the output on noisy input.
        self.metrics[..2].fill(0);
        for step in 1..steps {
            let distances = self.step_distances(symbols, step);
            for state in (0..2 << step).rev() {
                let distance = distance(&distances, self.table[state]);
                self.metrics[state] = self.metrics[state >> 1].wrapping_add(distance);
            }
        }
    }

    /// Full add-compare-select steps, in runs that end at a renormalisation, a
    /// traceback, or the end of the history ring.
    fn run(&mut self, symbols: Symbols<'_>, start: usize, end: usize, out: &mut BitSink<'_>) {
        let mut step = start;
        while step < end {
            let count = (end - step)
                .min(self.history.contiguous())
                .min(self.renormalise_every - self.since_renormalise);
            self.fill_distances(symbols, step, count);
            let distances = &self.distances[..count * self.acs.groups()];
            let rows = self.history.next_rows(count);
            let total = symbols.bit_distance() * self.rate as u16;
            self.acs.run(&mut self.metrics, &mut self.next, distances, total, rows);
            self.finish_steps(count, 1, out);
            step += count;
        }
    }

    /// Closing steps: only zeros shift in, so each step halves the live states.
    fn wind_down(&mut self, symbols: Symbols<'_>, start: usize, end: usize, out: &mut BitSink<'_>) {
        let states = self.metrics.len();
        for step in start..end {
            let stride = 1 << (self.order - (end - step));
            let distances = self.step_distances(symbols, step);
            let mut survivors = [0u64; 512];
            for state in (0..states).step_by(stride) {
                let low =
                    self.metrics[state / 2].wrapping_add(distance(&distances, self.table[state]));
                let high = self.metrics[(states + state) / 2]
                    .wrapping_add(distance(&distances, self.table[states + state]));
                // Ties go to the high predecessor here and to the low one in the
                // main loop. This keeps the output identical to the C library.
                self.next[state] = low.min(high);
                survivors[state / 64] |= u64::from(low >= high) << (state % 64);
            }
            let row = self.history.next_rows(1);
            row.copy_from_slice(&survivors[..row.len()]);
            std::mem::swap(&mut self.metrics, &mut self.next);
            self.finish_steps(1, stride, out);
        }
    }

    /// Accounts for `count` new history rows. Every `stride`th state is live.
    fn finish_steps(&mut self, count: usize, stride: usize, out: &mut BitSink<'_>) {
        self.history.advance(count);
        self.since_renormalise += count;
        if self.since_renormalise == self.renormalise_every {
            self.since_renormalise = 0;
            self.acs.renormalise(&mut self.metrics, stride);
        }
        if self.history.is_full() {
            let best = self.acs.best_state(&self.metrics, stride);
            self.history.traceback(best, self.keep, out);
        }
    }

    /// Computes the branch metric tables of `count` steps from `step` on.
    fn fill_distances(&mut self, symbols: Symbols<'_>, step: usize, count: usize) {
        let groups = self.acs.groups();
        let tables = &mut self.distances[..count * groups];
        match symbols {
            Symbols::Soft(soft) => {
                let soft = &soft[step * self.rate..][..count * self.rate];
                match self.rate {
                    2 => soft_distances::<2>(soft, tables),
                    3 => soft_distances::<3>(soft, tables),
                    rate => {
                        for (symbol, tables) in
                            soft.chunks_exact(rate).zip(tables.chunks_exact_mut(groups))
                        {
                            for (bits, table) in symbol.chunks(GROUP_BITS).zip(tables) {
                                match bits.len() {
                                    1 => soft_distances::<1>(bits, std::slice::from_mut(table)),
                                    2 => soft_distances::<2>(bits, std::slice::from_mut(table)),
                                    _ => soft_distances::<3>(bits, std::slice::from_mut(table)),
                                }
                            }
                        }
                    }
                }
            }
            Symbols::Hard(encoded) => match self.rate {
                2 => hard_distances::<2>(encoded, step, tables),
                3 => hard_distances::<3>(encoded, step, tables),
                rate => {
                    for (i, tables) in tables.chunks_exact_mut(groups).enumerate() {
                        let mut symbol = hard_symbol(encoded, step + i, rate);
                        for table in tables {
                            *table = HARD_DISTANCES[usize::from(symbol % 8)];
                            symbol >>= GROUP_BITS;
                        }
                    }
                }
            },
        }
    }

    /// The tables of a single step. Unused groups are zero.
    fn step_distances(&mut self, symbols: Symbols<'_>, step: usize) -> [Distances; MAX_GROUPS] {
        self.fill_distances(symbols, step, 1);
        let mut tables = [Distances::default(); MAX_GROUPS];
        let groups = self.acs.groups();
        tables[..groups].copy_from_slice(&self.distances[..groups]);
        tables
    }
}

/// Total distance between a received symbol and the code symbol `expected`.
fn distance(tables: &[Distances; MAX_GROUPS], expected: u8) -> u16 {
    let group = |g: usize| usize::from(expected >> (g * GROUP_BITS)) % 8;
    tables.iter().enumerate().fold(0, |sum, (g, table)| sum + table.0[group(g)])
}

/// Sums `|received - expected|` over `BITS` soft bits, for every expected value.
#[inline(always)]
fn soft_distances<const BITS: usize>(soft: &[u8], tables: &mut [Distances]) {
    for (bits, table) in soft.as_chunks::<BITS>().0.iter().zip(tables) {
        let mut sums = [0u16; 8];
        for (j, &bit) in bits.iter().enumerate() {
            let zero = u16::from(bit);
            for value in 0..1 << j {
                sums[value | 1 << j] = sums[value] + (255 - zero);
                sums[value] += zero;
            }
        }
        table.0 = sums;
    }
}

/// Distances for a run of steps of a code with one group, from `step` on.
fn hard_distances<const RATE: usize>(encoded: &[u8], step: usize, tables: &mut [Distances]) {
    // The distance table for each received symbol, first transmitted bit on top.
    let by_symbol: [Distances; 8] = std::array::from_fn(|symbol| {
        HARD_DISTANCES[(symbol as u8).reverse_bits() as usize >> (8 - RATE)]
    });
    let single = |step| HARD_DISTANCES[usize::from(hard_symbol(encoded, step, RATE))];
    // Eight symbols fill a whole number of bytes, so start at a multiple of eight.
    let head = (step.next_multiple_of(8) - step).min(tables.len());
    let (head, tables) = tables.split_at_mut(head);
    for (i, table) in head.iter_mut().enumerate() {
        *table = single(step + i);
    }
    let step = step + head.len();
    let (blocks, rest) = tables.as_chunks_mut::<8>();
    let (bytes, _) = encoded.get(step / 8 * RATE..).unwrap_or(&[]).as_chunks::<RATE>();
    for (block, bytes) in blocks.iter_mut().zip(bytes) {
        let word = bytes.iter().fold(0u32, |word, &byte| word << 8 | u32::from(byte));
        for (i, table) in block.iter_mut().enumerate() {
            *table = by_symbol[(word >> (RATE * (7 - i))) as usize % (1 << RATE)];
        }
    }
    let step = step + 8 * blocks.len();
    for (i, table) in rest.iter_mut().enumerate() {
        *table = single(step + i);
    }
}

/// Hamming distances between a received 3-bit group and every expected value.
const HARD_DISTANCES: [Distances; 8] = {
    let mut tables = [Distances([0; 8]); 8];
    let mut i = 0;
    while i < 64 {
        tables[i / 8].0[i % 8] = ((i / 8) ^ (i % 8)).count_ones() as u16;
        i += 1;
    }
    tables
};

/// Extracts the `index`th symbol, with the first transmitted bit in bit 0.
fn hard_symbol(encoded: &[u8], index: usize, rate: usize) -> u8 {
    let bit = index * rate;
    let first = encoded[bit / 8];
    let second = encoded.get(bit / 8 + 1).copied().unwrap_or(0);
    let window = u16::from_be_bytes([first, second]) << (bit % 8);
    // Keep the top `rate` bits of the 16-bit window.
    let symbol = (window >> (16 - rate)) as u8;
    symbol.reverse_bits() >> (8 - rate)
}
