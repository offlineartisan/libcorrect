/// A ring of survivor decisions, one bit per state per step.
///
/// A set bit means that the best path into a state came from the predecessor
/// whose oldest register bit is one. That oldest bit is the decoded bit.
pub(super) struct History {
    rows: Vec<u64>,
    /// Words per row.
    stride: usize,
    /// Rows in the ring.
    capacity: usize,
    /// Next row to write.
    index: usize,
    /// Rows not yet decoded.
    len: usize,
    /// Number of bits in a state index.
    state_bits: u32,
}

impl History {
    pub(super) fn new(states: usize, capacity: usize) -> Self {
        let stride = states.div_ceil(64);
        Self {
            rows: vec![0; stride * capacity],
            stride,
            capacity,
            index: 0,
            len: 0,
            state_bits: states.trailing_zeros(),
        }
    }

    pub(super) fn reset(&mut self) {
        self.index = 0;
        self.len = 0;
    }

    pub(super) fn is_full(&self) -> bool {
        self.len == self.capacity
    }

    /// Number of rows that can be written contiguously before the ring wraps
    /// or fills.
    pub(super) fn contiguous(&self) -> usize {
        self.capacity - self.index.max(self.len)
    }

    /// The next `count` rows, for the caller to fill.
    pub(super) fn next_rows(&mut self, count: usize) -> &mut [u64] {
        &mut self.rows[self.index * self.stride..][..count * self.stride]
    }

    pub(super) fn advance(&mut self, count: usize) {
        self.index += count;
        if self.index == self.capacity {
            self.index = 0;
        }
        self.len += count;
    }

    /// Walks back from `state`, skips the newest `keep` steps, and writes the
    /// bits of all older steps to `out`. The skipped steps stay in the ring.
    pub(super) fn traceback(&mut self, state: usize, keep: usize, out: &mut BitSink<'_>) {
        // The common state counts, up to 64 and 256, get their own copies.
        match self.stride {
            1 => self.walk::<1>(state, keep, out),
            4 => self.walk::<4>(state, keep, out),
            _ => self.walk::<0>(state, keep, out),
        }
        self.len = keep;
    }

    /// `STRIDE` is the row width in words, or 0 to read it at run time.
    fn walk<const STRIDE: usize>(&self, state: usize, keep: usize, out: &mut BitSink<'_>) {
        let mut path = Path::<STRIDE> {
            rows: &self.rows,
            stride: if STRIDE == 0 { self.stride } else { STRIDE },
            capacity: self.capacity,
            index: self.index,
            state_shift: 64 - self.state_bits,
            register: (state as u64) << (64 - self.state_bits),
        };
        path.step_back(keep);
        out.write_back(self.len - keep, |count| {
            path.step_back(count);
            path.register
        });
    }
}

/// A path that is being followed from newer to older states.
struct Path<'a, const STRIDE: usize> {
    rows: &'a [u64],
    stride: usize,
    capacity: usize,
    /// One past the next row to read. Zero means the end of the ring.
    index: usize,
    state_shift: u32,
    /// The state, in the top bits. A step back shifts the decoded bit in at the top,
    /// as the oldest bit of the older state. So this also collects the last 64
    /// decoded bits, in the order in which they were sent.
    register: u64,
}

impl<const STRIDE: usize> Path<'_, STRIDE> {
    #[inline(always)]
    fn step_back(&mut self, mut count: usize) {
        let stride = if STRIDE == 0 { self.stride } else { STRIDE };
        while count > 0 {
            if self.index == 0 {
                self.index = self.capacity;
            }
            let run = count.min(self.index);
            count -= run;
            let rows = &self.rows[(self.index - run) * stride..self.index * stride];
            self.index -= run;
            let mut register = self.register;
            for row in rows.chunks_exact(stride).rev() {
                let state = (register >> self.state_shift) as usize;
                // Row widths are powers of two and cover every state, so the mask
                // changes nothing. It elides the bounds check.
                let word = row[(state / 64) & (stride - 1)];
                register = register >> 1 | (word >> (state % 64)) << 63;
            }
            self.register = register;
        }
    }
}

/// Packs decoded bits into bytes, most significant bit first.
pub(super) struct BitSink<'a> {
    bytes: &'a mut [u8],
    /// Bits written so far.
    bits: usize,
    /// The `bits % 8` bits that do not yet fill a byte, left-aligned.
    partial: u8,
}

impl<'a> BitSink<'a> {
    pub(super) fn new(bytes: &'a mut [u8]) -> Self {
        Self { bytes, bits: 0, partial: 0 }
    }

    /// Appends `count` bits, produced from last to first. `previous(n)` must return
    /// the `n` bits before those it returned last, in the top bits of the result.
    #[inline(always)]
    fn write_back(&mut self, count: usize, mut previous: impl FnMut(usize) -> u64) {
        let start = self.bits;
        let end = start + count;
        let mut partial = if start / 8 == end / 8 { self.partial } else { 0 };
        let mut position = end;
        while position > start {
            if position.is_multiple_of(8) && position - start >= 64 {
                position -= 64;
                self.bytes[position / 8..][..8].copy_from_slice(&previous(64).to_be_bytes());
                continue;
            }
            // Finish at a byte boundary or at the start.
            let index = (position - 1) / 8;
            let first = start.max(8 * index);
            let bits =
                (previous(position - first) >> 56) as u8 & !(0xff >> 1 >> (position - first - 1));
            let mut byte = bits >> (first % 8);
            position = first;
            if index == end / 8 {
                partial |= byte;
            } else {
                if index == start / 8 {
                    // Join the bits left over from the previous call.
                    byte |= self.partial;
                }
                self.bytes[index] = byte;
            }
        }
        self.partial = partial;
        self.bits = end;
    }
}
