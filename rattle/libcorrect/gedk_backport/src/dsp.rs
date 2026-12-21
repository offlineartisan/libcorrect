//! Pure-Rust port of `quiet/libcorrect` (commit `ee82e6673a80`):
//! - Convolutional codes (encoder, hard-decision Viterbi decoder, linear soft-decision Viterbi decoder)
//! - Reed-Solomon GF(2^8) codes (encoder, Berlekamp-Massey / Chien / Forney decoder, erasures, shortened blocks)

#[cfg(feature = "rattle")]
use crate::rattle_bridge::{self, RattleMode};

// ---------------------------------------------------------------------------
// Standard convolutional polynomials (octal in upstream correct.h)
// ---------------------------------------------------------------------------
pub const CONV_R12_6_POLY: [u16; 2] = [0o73, 0o61];
pub const CONV_R12_7_POLY: [u16; 2] = [0o161, 0o127];
pub const CONV_R12_8_POLY: [u16; 2] = [0o225, 0o373];
pub const CONV_R12_9_POLY: [u16; 2] = [0o767, 0o545];
pub const CONV_R13_6_POLY: [u16; 3] = [0o53, 0o75, 0o47];
pub const CONV_R13_7_POLY: [u16; 3] = [0o137, 0o153, 0o121];
pub const CONV_R13_8_POLY: [u16; 3] = [0o333, 0o257, 0o351];
pub const CONV_R13_9_POLY: [u16; 3] = [0o417, 0o627, 0o675];

// Standard Reed-Solomon primitive polynomials
pub const RS_POLY_STD: u16 = 0x11d;
pub const RS_POLY_CCSDS: u16 = 0x187;

// ---------------------------------------------------------------------------
// Bit reader & writer (exact match to src/convolutional/bit.c)
// ---------------------------------------------------------------------------

const REVERSE_TABLE: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        t[i] = ((b & 0x80) >> 7)
            | ((b & 0x40) >> 5)
            | ((b & 0x20) >> 3)
            | ((b & 0x10) >> 1)
            | ((b & 0x08) << 1)
            | ((b & 0x04) << 3)
            | ((b & 0x02) << 5)
            | ((b & 0x01) << 7);
        i += 1;
    }
    t
};

struct BitWriter<'a> {
    bytes: &'a mut [u8],
    byte_index: usize,
    current_byte: u8,
    current_byte_len: usize,
}

impl<'a> BitWriter<'a> {
    fn new(bytes: &'a mut [u8]) -> Self {
        Self {
            bytes,
            byte_index: 0,
            current_byte: 0,
            current_byte_len: 0,
        }
    }

    #[inline]
    fn write_1(&mut self, val: u8) {
        self.current_byte |= val & 1;
        self.current_byte_len += 1;
        if self.current_byte_len == 8 {
            self.bytes[self.byte_index] = self.current_byte;
            self.byte_index += 1;
            self.current_byte_len = 0;
            self.current_byte = 0;
        } else {
            self.current_byte <<= 1;
        }
    }

    #[inline]
    fn write(&mut self, mut val: u32, n: usize) {
        for _ in 0..n {
            self.write_1((val & 1) as u8);
            val >>= 1;
        }
    }

    fn write_bitlist_reversed(&mut self, l: &[u8]) {
        let mut len = l.len();
        if len == 0 {
            return;
        }
        let mut idx = len - 1;
        let mut byte_index = self.byte_index;

        if self.current_byte_len != 0 {
            let close_len = (8 - self.current_byte_len).min(len);
            let mut b = self.current_byte as u16;
            for _ in 0..close_len {
                b |= l[idx] as u16;
                b <<= 1;
                if idx > 0 {
                    idx -= 1;
                }
            }
            len -= close_len;
            if self.current_byte_len + close_len == 8 {
                b >>= 1;
                self.bytes[byte_index] = b as u8;
                byte_index += 1;
            } else {
                self.current_byte = b as u8;
                self.current_byte_len += close_len;
                return;
            }
        }

        let full_bytes = len / 8;
        for _ in 0..full_bytes {
            self.bytes[byte_index] = (l[idx] << 7)
                | (l[idx - 1] << 6)
                | (l[idx - 2] << 5)
                | (l[idx - 3] << 4)
                | (l[idx - 4] << 3)
                | (l[idx - 5] << 2)
                | (l[idx - 6] << 1)
                | l[idx - 7];
            byte_index += 1;
            idx = idx.wrapping_sub(8);
        }

        len -= 8 * full_bytes;
        let mut b = 0u16;
        for _ in 0..len {
            b |= l[idx] as u16;
            b <<= 1;
            idx = idx.wrapping_sub(1);
        }

        self.current_byte = b as u8;
        self.byte_index = byte_index;
        self.current_byte_len = len;
    }

    fn flush_byte(&mut self) {
        if self.current_byte_len != 0 {
            self.current_byte <<= 8 - self.current_byte_len;
            self.bytes[self.byte_index] = self.current_byte;
            self.byte_index += 1;
            self.current_byte_len = 0;
        }
    }

    fn length(&self) -> usize {
        self.byte_index
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    byte_index: usize,
    current_byte: u8,
    current_byte_len: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            byte_index: 0,
            current_byte: if bytes.is_empty() { 0 } else { bytes[0] },
            current_byte_len: 8,
        }
    }

    #[inline]
    fn read(&mut self, mut n: usize) -> u8 {
        let mut read: u32 = 0;
        let n_copy = n;
        if self.current_byte_len < n {
            read = (self.current_byte as u32) & ((1u32 << self.current_byte_len) - 1);
            self.byte_index += 1;
            self.current_byte = self.bytes[self.byte_index];
            n -= self.current_byte_len;
            self.current_byte_len = 8;
            read <<= n;
        }
        let copy_mask = ((1u32 << n) - 1) << (self.current_byte_len - n);
        read |= ((self.current_byte as u32) & copy_mask) >> (self.current_byte_len - n);
        self.current_byte_len -= n;
        REVERSE_TABLE[read as usize] >> (8 - n_copy)
    }
}

// ---------------------------------------------------------------------------
// Convolutional Encoder / Viterbi Decoder
// ---------------------------------------------------------------------------

struct PairLookup {
    keys: Vec<u32>,
    outputs: Vec<u32>,
    outputs_len: usize,
    output_mask: u32,
    output_width: usize,
    distances: Vec<u32>,
}

impl PairLookup {
    fn new(rate: usize, order: usize, table: &[u32]) -> Self {
        let half = 1usize << (order - 1);
        let mut keys = vec![0u32; half];
        let mut outputs = vec![0u32; 1usize << (rate * 2)];
        let mut inv_outputs = vec![0u32; 1usize << (rate * 2)];
        let mut output_counter = 1u32;

        for i in 0..half {
            let out = (table[i * 2 + 1] << rate) | table[i * 2];
            if inv_outputs[out as usize] == 0 {
                inv_outputs[out as usize] = output_counter;
                outputs[output_counter as usize] = out;
                output_counter += 1;
            }
            keys[i] = inv_outputs[out as usize];
        }

        let outputs_len = output_counter as usize;
        Self {
            keys,
            outputs,
            outputs_len,
            output_mask: (1u32 << rate) - 1,
            output_width: rate,
            distances: vec![0u32; outputs_len],
        }
    }

    fn fill_distance(&mut self, distances: &[u16]) {
        for i in 1..self.outputs_len {
            let concat_out = self.outputs[i];
            let i_0 = (concat_out & self.output_mask) as usize;
            let i_1 = (concat_out >> self.output_width) as usize;
            self.distances[i] = ((distances[i_1] as u32) << 16) | (distances[i_0] as u32);
        }
    }
}

struct HistoryBuffer {
    min_traceback_length: usize,
    cap: usize,
    num_states: usize,
    highbit: usize,
    history: Vec<u8>, // cap * num_states flattened
    fetched: Vec<u8>,
    index: usize,
    len: usize,
    renormalize_counter: usize,
    renormalize_interval: usize,
}

impl HistoryBuffer {
    fn new(
        min_traceback_length: usize,
        traceback_group_length: usize,
        renormalize_interval: usize,
        num_states: usize,
        highbit: usize,
    ) -> Self {
        let cap = min_traceback_length + traceback_group_length;
        Self {
            min_traceback_length,
            cap,
            num_states,
            highbit,
            history: vec![0u8; cap * num_states],
            fetched: vec![0u8; cap],
            index: 0,
            len: 0,
            renormalize_counter: 0,
            renormalize_interval,
        }
    }

    fn reset(&mut self) {
        self.len = 0;
        self.index = 0;
        // Note: upstream history_buffer_reset intentionally does NOT reset renormalize_counter
        // except on creation; keeping exact parity across single/multi decode calls.
    }

    fn current_slice_mut(&mut self) -> &mut [u8] {
        let start = self.index * self.num_states;
        &mut self.history[start..start + self.num_states]
    }

    fn search(&self, distances: &[u16], search_every: usize) -> usize {
        let mut bestpath = 0usize;
        let mut leasterror = u16::MAX;
        let mut state = 0usize;
        while state < self.num_states {
            if distances[state] < leasterror {
                leasterror = distances[state];
                bestpath = state;
            }
            state += search_every;
        }
        bestpath
    }

    fn renormalize(&self, distances: &mut [u16], min_register: usize) {
        let min_distance = distances[min_register];
        for d in &mut distances[..self.num_states] {
            *d = d.wrapping_sub(min_distance);
        }
    }

    fn traceback(&mut self, mut bestpath: usize, min_tb: usize, output: &mut BitWriter<'_>) {
        let mut fetched_index = 0usize;
        let highbit = self.highbit;
        let mut index = self.index;
        let cap = self.cap;
        let ns = self.num_states;

        for _ in 0..min_tb {
            if index == 0 {
                index = cap - 1;
            } else {
                index -= 1;
            }
            let hist = self.history[index * ns + bestpath];
            let pathbit = if hist != 0 { highbit } else { 0 };
            bestpath |= pathbit;
            bestpath >>= 1;
        }

        let len = self.len;
        for _ in min_tb..len {
            if index == 0 {
                index = cap - 1;
            } else {
                index -= 1;
            }
            let hist = self.history[index * ns + bestpath];
            let pathbit = if hist != 0 { highbit } else { 0 };
            bestpath |= pathbit;
            bestpath >>= 1;
            self.fetched[fetched_index] = if pathbit != 0 { 1 } else { 0 };
            fetched_index += 1;
        }

        output.write_bitlist_reversed(&self.fetched[..fetched_index]);
        self.len -= fetched_index;
    }

    fn process_skip(&mut self, distances: &mut [u16], output: &mut BitWriter<'_>, skip: usize) {
        self.index += 1;
        if self.index == self.cap {
            self.index = 0;
        }
        self.renormalize_counter += 1;
        self.len += 1;

        if self.renormalize_counter == self.renormalize_interval {
            self.renormalize_counter = 0;
            let bestpath = self.search(distances, skip);
            self.renormalize(distances, bestpath);
            if self.len == self.cap {
                self.traceback(bestpath, self.min_traceback_length, output);
            }
        } else if self.len == self.cap {
            let bestpath = self.search(distances, skip);
            self.traceback(bestpath, self.min_traceback_length, output);
        }
    }

    fn flush(&mut self, output: &mut BitWriter<'_>) {
        self.traceback(0, 0, output);
    }
}

#[inline]
fn metric_distance(x: u32, y: u32) -> u16 {
    (x ^ y).count_ones() as u16
}

#[inline]
fn metric_soft_distance_linear(mut hard_x: u32, soft_y: &[u8], len: usize) -> u16 {
    let mut dist: u16 = 0;
    for i in 0..len {
        let soft_x: i32 = if (hard_x & 1) != 0 { 255 } else { 0 };
        hard_x >>= 1;
        let d = (soft_y[i] as i32) - soft_x;
        dist = dist.wrapping_add(d.unsigned_abs() as u16);
    }
    dist
}

pub struct Convolutional {
    rate: usize,
    order: usize,
    table: Vec<u32>,
    #[allow(dead_code)]
    table_u8: Vec<u8>,
    #[allow(dead_code)]
    rev_table: Vec<u8>,
    #[allow(dead_code)]
    low_sym: Vec<u8>,
    #[allow(dead_code)]
    high_sym: Vec<u8>,
    #[allow(dead_code)]
    sym_u8: Vec<u8>,
    #[allow(dead_code)]
    sym_b: Vec<u8>,
    #[allow(dead_code)]
    hard_syms: Vec<u8>,
    pair_lookup: PairLookup,
    distances: Vec<u16>,
    errors_a: Vec<u16>,
    errors_b: Vec<u16>,
    history_buffer: HistoryBuffer,
}

impl Convolutional {
    pub fn new(inv_rate: usize, order: usize, poly: &[u16]) -> Self {
        assert!(inv_rate >= 2 && poly.len() == inv_rate);
        assert!(order <= 16);
        let numstates = 1usize << order;
        let highbit = 1usize << (order - 1);
        let mut table = vec![0u32; numstates];
        let mut table_u8 = vec![0u8; numstates];
        let mut rev_table = vec![0u8; numstates];
        for i in 0..numstates {
            let mut out = 0u32;
            let mut mask = 1u32;
            for &p in poly {
                if ((i as u32 & p as u32).count_ones() & 1) != 0 {
                    out |= mask;
                }
                mask <<= 1;
            }
            table[i] = out;
            table_u8[i] = out as u8;
            let mut rev = 0u8;
            for r in 0..inv_rate {
                rev = (rev << 1) | (((out >> r) & 1) as u8);
            }
            rev_table[i] = rev;
        }
        let mut low_sym = vec![0u8; highbit];
        let mut high_sym = vec![0u8; highbit];
        let mut sym_u8 = vec![0u8; 2 * highbit];
        let mut sym_b = vec![0u8; 4 * highbit];
        for s in 0..highbit {
            let lo = table_u8[s];
            let hi = table_u8[highbit + s];
            low_sym[s] = lo;
            high_sym[s] = hi;
            sym_u8[s] = lo;
            sym_u8[highbit + s] = hi;
            sym_b[2 * s] = 2 * lo;
            sym_b[2 * s + 1] = 2 * lo + 1;
            sym_b[2 * highbit + 2 * s] = 2 * hi;
            sym_b[2 * highbit + 2 * s + 1] = 2 * hi + 1;
        }
        let pair_lookup = PairLookup::new(inv_rate, order, &table);
        let max_error_per_input = (inv_rate as u64) * 255u64;
        let renormalize_interval = (u16::MAX as u64 / max_error_per_input) as usize;
        let history_buffer = HistoryBuffer::new(
            5 * order,
            15 * order,
            renormalize_interval,
            numstates / 2,
            highbit,
        );
        Self {
            rate: inv_rate,
            order,
            table,
            table_u8,
            rev_table,
            low_sym,
            high_sym,
            sym_u8,
            sym_b,
            hard_syms: Vec::new(),
            pair_lookup,
            distances: vec![0u16; 1usize << inv_rate],
            errors_a: vec![0u16; numstates],
            errors_b: vec![0u16; numstates],
            history_buffer,
        }
    }

    pub fn encode_len(&self, msg_len: usize) -> usize {
        self.rate * (8 * msg_len + self.order + 1)
    }

    pub fn encode(&self, msg: &[u8], encoded: &mut [u8]) -> usize {
        #[cfg(feature = "rattle")]
        {
            let mode = rattle_bridge::current_mode();
            if (self.rate == 2 || self.rate == 3)
                && (2..=12).contains(&self.order)
                && msg.len() <= 65536
            {
                match mode {
                    RattleMode::Base | RattleMode::All => {
                        return rattle_bridge::conv_encode_bits_base(
                            msg,
                            &self.table_u8,
                            self.rate,
                            self.order,
                            encoded,
                        );
                    }
                    RattleMode::Opt => {
                        return rattle_bridge::conv_encode_bits_opt(
                            msg,
                            &self.rev_table,
                            self.rate,
                            self.order,
                            encoded,
                        );
                    }
                    RattleMode::Rust => {}
                }
            }
        }

        // Pure-Rust Bucket A backport: byte-at-a-time encoder using precomputed `rev_table`.
        if (self.rate == 2 || self.rate == 3) && (2..=12).contains(&self.order) {
            return conv_encode_fast(msg, &self.rev_table, self.rate, self.order, encoded);
        }

        let mut shiftregister: usize = 0;
        let shiftmask: usize = (1usize << self.order) - 1;
        let encoded_len_bits = self.encode_len(msg.len());
        let encoded_len = encoded_len_bits.div_ceil(8);
        let mut writer = BitWriter::new(&mut encoded[..encoded_len]);
        let mut reader = BitReader::new(msg);

        for _ in 0..(8 * msg.len()) {
            shiftregister = ((shiftregister << 1) | (reader.read(1) as usize)) & shiftmask;
            let out = self.table[shiftregister];
            writer.write(out, self.rate);
        }
        for _ in 0..(self.order + 1) {
            shiftregister = (shiftregister << 1) & shiftmask;
            let out = self.table[shiftregister];
            writer.write(out, self.rate);
        }
        writer.flush_byte();
        encoded_len_bits
    }

    fn decode_impl(
        &mut self,
        num_encoded_bits: usize,
        hard: Option<&[u8]>,
        soft: Option<&[u8]>,
        msg: &mut [u8],
    ) -> isize {
        if !num_encoded_bits.is_multiple_of(self.rate) {
            return -1;
        }
        let sets = num_encoded_bits / self.rate;
        let mut reader = hard.map(BitReader::new);
        let mut writer = BitWriter::new(msg);

        self.errors_a.fill(0);
        self.errors_b.fill(0);
        self.history_buffer.reset();
        // Match fresh decoder behavior when re-using or fresh-constructing:
        // upstream creates history_buffer once with renormalize_counter=0 on init.
        // Callers in oracle create a fresh Convolutional per case, or keep counter monotonic.
        let mut read_is_a = true;

        // 1. Warmup
        let warmup_end = (self.order - 1).min(sets);
        for i in 0..warmup_end {
            let out = if let Some(ref mut r) = reader {
                r.read(self.rate) as u32
            } else {
                0
            };
            let (read_errors, write_errors) = if read_is_a {
                (&self.errors_a[..], &mut self.errors_b[..])
            } else {
                (&self.errors_b[..], &mut self.errors_a[..])
            };
            for j in 0..(1usize << (i + 1)) {
                let last = j >> 1;
                let dist = if let Some(s) = soft {
                    metric_soft_distance_linear(
                        self.table[j],
                        &s[i * self.rate..(i + 1) * self.rate],
                        self.rate,
                    )
                } else {
                    metric_distance(self.table[j], out)
                };
                write_errors[j] = dist.wrapping_add(read_errors[last]);
            }
            read_is_a = !read_is_a;
        }

        // 2. Inner
        let highbit = 1usize << (self.order - 1);
        let highbase = highbit >> 1;
        let num_iter = highbit << 1;
        let rate_states = 1usize << self.rate;
        let inner_start = self.order - 1;
        let inner_end = sets - self.order + 1;

        #[cfg(feature = "rattle")]
        let handled_inner = {
            let mode = rattle_bridge::current_mode();
            match mode {
                RattleMode::Opt
                    if (self.rate == 2 || self.rate == 3)
                        && highbit.is_multiple_of(16)
                        && inner_end >= inner_start =>
                {
                    let inner_steps = inner_end - inner_start;
                    if let Some(s) = soft {
                        let mut step = 0usize;
                        let cap = self.history_buffer.cap;
                        let renorm_iv = self.history_buffer.renormalize_interval;
                        let min_tb = self.history_buffer.min_traceback_length;
                        while step < inner_steps {
                            let rem = inner_steps - step;
                            let until_renorm = renorm_iv - self.history_buffer.renormalize_counter;
                            let until_tb = cap - self.history_buffer.len;
                            let chunk = rem.min(until_renorm).min(until_tb);
                            let soft_off = (inner_start + step) * self.rate;
                            if highbit == 64 {
                                let cur_errors = if read_is_a {
                                    &mut self.errors_a[..]
                                } else {
                                    &mut self.errors_b[..]
                                };
                                rattle_bridge::viterbi_inner_k7_soft_opt(
                                    &s[soft_off..],
                                    &self.sym_b,
                                    cur_errors,
                                    &mut self.history_buffer.history,
                                    self.rate,
                                    self.history_buffer.index,
                                    cap,
                                    chunk,
                                );
                            } else if highbit == 256 && self.rate == 2 {
                                read_is_a = rattle_bridge::viterbi_inner_k9_soft_r2_opt(
                                    &s[soft_off..],
                                    &self.sym_b,
                                    &mut self.errors_a,
                                    &mut self.errors_b,
                                    &mut self.history_buffer.history,
                                    self.history_buffer.index,
                                    cap,
                                    chunk,
                                    read_is_a,
                                );
                            } else {
                                read_is_a = rattle_bridge::viterbi_inner_block_soft_opt(
                                    &s[soft_off..],
                                    self.rate,
                                    &self.low_sym,
                                    &self.high_sym,
                                    &mut self.errors_a,
                                    &mut self.errors_b,
                                    &mut self.history_buffer.history,
                                    highbit,
                                    self.history_buffer.index,
                                    cap,
                                    chunk,
                                    read_is_a,
                                );
                            }
                            self.history_buffer.index = (self.history_buffer.index + chunk) % cap;
                            self.history_buffer.renormalize_counter += chunk;
                            self.history_buffer.len += chunk;
                            let cur_errors = if read_is_a {
                                &mut self.errors_a[..]
                            } else {
                                &mut self.errors_b[..]
                            };
                            if self.history_buffer.renormalize_counter == renorm_iv {
                                self.history_buffer.renormalize_counter = 0;
                                let bestpath = rattle_bridge::viterbi_search_and_renorm_opt(
                                    cur_errors, highbit, true,
                                );
                                if self.history_buffer.len == cap {
                                    self.history_buffer.traceback(bestpath, min_tb, &mut writer);
                                }
                            } else if self.history_buffer.len == cap {
                                let bestpath = rattle_bridge::viterbi_search_and_renorm_opt(
                                    cur_errors, highbit, false,
                                );
                                self.history_buffer.traceback(bestpath, min_tb, &mut writer);
                            }
                            step += chunk;
                        }
                        true
                    } else if let Some(ref mut r) = reader {
                        self.hard_syms.clear();
                        self.hard_syms.reserve(inner_steps);
                        if self.rate == 2 {
                            const REV2: [u8; 4] = [0, 2, 1, 3];
                            let enc = hard.unwrap();
                            let mut bit_pos = inner_start * 2;
                            for _ in 0..inner_steps {
                                let byte = enc[bit_pos >> 3];
                                let shift = 6 - (bit_pos & 6);
                                self.hard_syms.push(REV2[((byte >> shift) & 3) as usize]);
                                bit_pos += 2;
                            }
                            // Advance reader to tail position
                            let total_bits = inner_end * 2;
                            r.byte_index = total_bits >> 3;
                            r.current_byte = if r.byte_index < enc.len() {
                                enc[r.byte_index]
                            } else {
                                0
                            };
                            r.current_byte_len = 8 - (total_bits & 7);
                        } else {
                            for _ in 0..inner_steps {
                                self.hard_syms.push(r.read(self.rate));
                            }
                        }
                        let mut step = 0usize;
                        let cap = self.history_buffer.cap;
                        let renorm_iv = self.history_buffer.renormalize_interval;
                        let min_tb = self.history_buffer.min_traceback_length;
                        while step < inner_steps {
                            let rem = inner_steps - step;
                            let until_renorm = renorm_iv - self.history_buffer.renormalize_counter;
                            let until_tb = cap - self.history_buffer.len;
                            let chunk = rem.min(until_renorm).min(until_tb);
                            if highbit == 64 {
                                let cur_errors = if read_is_a {
                                    &mut self.errors_a[..]
                                } else {
                                    &mut self.errors_b[..]
                                };
                                rattle_bridge::viterbi_inner_k7_hard_opt(
                                    &self.hard_syms[step..],
                                    &self.sym_u8,
                                    cur_errors,
                                    &mut self.history_buffer.history,
                                    self.rate,
                                    self.history_buffer.index,
                                    cap,
                                    chunk,
                                );
                            } else {
                                read_is_a = rattle_bridge::viterbi_inner_block_hard_opt(
                                    &self.hard_syms[step..],
                                    self.rate,
                                    &self.low_sym,
                                    &self.high_sym,
                                    &mut self.errors_a,
                                    &mut self.errors_b,
                                    &mut self.history_buffer.history,
                                    highbit,
                                    self.history_buffer.index,
                                    cap,
                                    chunk,
                                    read_is_a,
                                );
                            }
                            self.history_buffer.index = (self.history_buffer.index + chunk) % cap;
                            self.history_buffer.renormalize_counter += chunk;
                            self.history_buffer.len += chunk;
                            let cur_errors = if read_is_a {
                                &mut self.errors_a[..]
                            } else {
                                &mut self.errors_b[..]
                            };
                            if self.history_buffer.renormalize_counter == renorm_iv {
                                self.history_buffer.renormalize_counter = 0;
                                let bestpath = rattle_bridge::viterbi_search_and_renorm_opt(
                                    cur_errors, highbit, true,
                                );
                                if self.history_buffer.len == cap {
                                    self.history_buffer.traceback(bestpath, min_tb, &mut writer);
                                }
                            } else if self.history_buffer.len == cap {
                                let bestpath = rattle_bridge::viterbi_search_and_renorm_opt(
                                    cur_errors, highbit, false,
                                );
                                self.history_buffer.traceback(bestpath, min_tb, &mut writer);
                            }
                            step += chunk;
                        }
                        true
                    } else {
                        false
                    }
                }
                RattleMode::Base | RattleMode::All if highbit.is_multiple_of(2) => {
                    for i in inner_start..inner_end {
                        if let Some(s) = soft {
                            let sym = &s[i * self.rate..(i + 1) * self.rate];
                            if self.rate == 2 {
                                rattle_bridge::branch_metric_soft_r2_base(
                                    sym[0],
                                    sym[1],
                                    &mut self.distances,
                                );
                            } else if self.rate == 3 {
                                rattle_bridge::branch_metric_soft_r3_base(
                                    sym[0],
                                    sym[1],
                                    sym[2],
                                    &mut self.distances,
                                );
                            } else {
                                for j in 0..rate_states {
                                    self.distances[j] =
                                        metric_soft_distance_linear(j as u32, sym, self.rate);
                                }
                            }
                        } else if let Some(ref mut r) = reader {
                            let out = r.read(self.rate) as u32;
                            for j in 0..rate_states {
                                self.distances[j] = metric_distance(j as u32, out);
                            }
                        }
                        let (read_errors, write_errors) = if read_is_a {
                            (&self.errors_a[..], &mut self.errors_b[..])
                        } else {
                            (&self.errors_b[..], &mut self.errors_a[..])
                        };
                        let history = self.history_buffer.current_slice_mut();
                        rattle_bridge::viterbi_acs_step_base(
                            read_errors,
                            write_errors,
                            history,
                            &self.low_sym,
                            &self.high_sym,
                            &self.distances,
                            highbit,
                        );
                        self.history_buffer.index += 1;
                        if self.history_buffer.index == self.history_buffer.cap {
                            self.history_buffer.index = 0;
                        }
                        self.history_buffer.renormalize_counter += 1;
                        self.history_buffer.len += 1;
                        if self.history_buffer.renormalize_counter
                            == self.history_buffer.renormalize_interval
                        {
                            self.history_buffer.renormalize_counter = 0;
                            let bestpath = self.history_buffer.search(write_errors, 1);
                            let min_val = write_errors[bestpath];
                            rattle_bridge::renormalize_u16_base(write_errors, highbit, min_val);
                            if self.history_buffer.len == self.history_buffer.cap {
                                self.history_buffer.traceback(
                                    bestpath,
                                    self.history_buffer.min_traceback_length,
                                    &mut writer,
                                );
                            }
                        } else if self.history_buffer.len == self.history_buffer.cap {
                            let bestpath = self.history_buffer.search(write_errors, 1);
                            self.history_buffer.traceback(
                                bestpath,
                                self.history_buffer.min_traceback_length,
                                &mut writer,
                            );
                        }
                        read_is_a = !read_is_a;
                    }
                    true
                }
                _ => false,
            }
        };
        #[cfg(not(feature = "rattle"))]
        let handled_inner = false;

        if !handled_inner {
            if (self.rate == 2 || self.rate == 3)
                && highbit.is_multiple_of(16)
                && inner_end >= inner_start
            {
                let inner_steps = inner_end - inner_start;
                let cap = self.history_buffer.cap;
                let renorm_iv = self.history_buffer.renormalize_interval;
                let min_tb = self.history_buffer.min_traceback_length;

                if let Some(s) = soft {
                    let mut step = 0usize;
                    while step < inner_steps {
                        let rem = inner_steps - step;
                        let until_renorm = renorm_iv - self.history_buffer.renormalize_counter;
                        let until_tb = cap - self.history_buffer.len;
                        let chunk = rem.min(until_renorm).min(until_tb);
                        let soft_off = (inner_start + step) * self.rate;
                        if highbit == 64 {
                            let cur_errors = if read_is_a {
                                &mut self.errors_a[..]
                            } else {
                                &mut self.errors_b[..]
                            };
                            viterbi_inner_k7_soft_rust(
                                &s[soft_off..],
                                &self.sym_b,
                                cur_errors,
                                &mut self.history_buffer.history,
                                self.rate,
                                self.history_buffer.index,
                                cap,
                                chunk,
                            );
                        } else {
                            read_is_a = viterbi_inner_general_soft_rust(
                                &s[soft_off..],
                                &self.sym_b,
                                &mut self.errors_a,
                                &mut self.errors_b,
                                &mut self.history_buffer.history,
                                self.rate,
                                highbit,
                                self.history_buffer.index,
                                cap,
                                chunk,
                                read_is_a,
                            );
                        }
                        self.history_buffer.index = (self.history_buffer.index + chunk) % cap;
                        self.history_buffer.renormalize_counter += chunk;
                        self.history_buffer.len += chunk;
                        let cur_errors = if read_is_a {
                            &mut self.errors_a[..]
                        } else {
                            &mut self.errors_b[..]
                        };
                        if self.history_buffer.renormalize_counter == renorm_iv {
                            self.history_buffer.renormalize_counter = 0;
                            let bestpath =
                                viterbi_search_and_renorm_rust(cur_errors, highbit, true);
                            if self.history_buffer.len == cap {
                                self.history_buffer.traceback(bestpath, min_tb, &mut writer);
                            }
                        } else if self.history_buffer.len == cap {
                            let bestpath =
                                viterbi_search_and_renorm_rust(cur_errors, highbit, false);
                            self.history_buffer.traceback(bestpath, min_tb, &mut writer);
                        }
                        step += chunk;
                    }
                } else if let Some(ref mut r) = reader {
                    self.hard_syms.clear();
                    self.hard_syms.reserve(inner_steps);
                    if self.rate == 2 {
                        const REV2: [u8; 4] = [0, 2, 1, 3];
                        let enc = hard.unwrap();
                        let mut bit_pos = inner_start * 2;
                        for _ in 0..inner_steps {
                            let byte = enc[bit_pos >> 3];
                            let shift = 6 - (bit_pos & 6);
                            self.hard_syms.push(REV2[((byte >> shift) & 3) as usize]);
                            bit_pos += 2;
                        }
                        let total_bits = inner_end * 2;
                        r.byte_index = total_bits >> 3;
                        r.current_byte = if r.byte_index < enc.len() {
                            enc[r.byte_index]
                        } else {
                            0
                        };
                        r.current_byte_len = 8 - (total_bits & 7);
                    } else {
                        for _ in 0..inner_steps {
                            self.hard_syms.push(r.read(self.rate));
                        }
                    }
                    let mut step = 0usize;
                    while step < inner_steps {
                        let rem = inner_steps - step;
                        let until_renorm = renorm_iv - self.history_buffer.renormalize_counter;
                        let until_tb = cap - self.history_buffer.len;
                        let chunk = rem.min(until_renorm).min(until_tb);
                        if highbit == 64 {
                            let cur_errors = if read_is_a {
                                &mut self.errors_a[..]
                            } else {
                                &mut self.errors_b[..]
                            };
                            viterbi_inner_k7_hard_rust(
                                &self.hard_syms[step..],
                                &self.sym_u8,
                                cur_errors,
                                &mut self.history_buffer.history,
                                self.rate,
                                self.history_buffer.index,
                                cap,
                                chunk,
                            );
                        } else {
                            read_is_a = viterbi_inner_general_hard_rust(
                                &self.hard_syms[step..],
                                &self.low_sym,
                                &self.high_sym,
                                &mut self.errors_a,
                                &mut self.errors_b,
                                &mut self.history_buffer.history,
                                self.rate,
                                highbit,
                                self.history_buffer.index,
                                cap,
                                chunk,
                                read_is_a,
                            );
                        }
                        self.history_buffer.index = (self.history_buffer.index + chunk) % cap;
                        self.history_buffer.renormalize_counter += chunk;
                        self.history_buffer.len += chunk;
                        let cur_errors = if read_is_a {
                            &mut self.errors_a[..]
                        } else {
                            &mut self.errors_b[..]
                        };
                        if self.history_buffer.renormalize_counter == renorm_iv {
                            self.history_buffer.renormalize_counter = 0;
                            let bestpath =
                                viterbi_search_and_renorm_rust(cur_errors, highbit, true);
                            if self.history_buffer.len == cap {
                                self.history_buffer.traceback(bestpath, min_tb, &mut writer);
                            }
                        } else if self.history_buffer.len == cap {
                            let bestpath =
                                viterbi_search_and_renorm_rust(cur_errors, highbit, false);
                            self.history_buffer.traceback(bestpath, min_tb, &mut writer);
                        }
                        step += chunk;
                    }
                }
            } else {
                for i in inner_start..inner_end {
                    if let Some(s) = soft {
                        let sym = &s[i * self.rate..(i + 1) * self.rate];
                        for j in 0..rate_states {
                            self.distances[j] =
                                metric_soft_distance_linear(j as u32, sym, self.rate);
                        }
                    } else if let Some(ref mut r) = reader {
                        let out = r.read(self.rate) as u32;
                        for j in 0..rate_states {
                            self.distances[j] = metric_distance(j as u32, out);
                        }
                    }

                    self.pair_lookup.fill_distance(&self.distances);

                    let (read_errors, write_errors) = if read_is_a {
                        (&self.errors_a[..], &mut self.errors_b[..])
                    } else {
                        (&self.errors_b[..], &mut self.errors_a[..])
                    };
                    let history = self.history_buffer.current_slice_mut();
                    let keys = &self.pair_lookup.keys;
                    let pdist = &self.pair_lookup.distances;

                    let mut low = 0usize;
                    let mut high = highbit;
                    let mut base = 0usize;
                    while high < num_iter {
                        for base_offset in 0..4 {
                            let offset = base_offset * 2;
                            let low_key = keys[base + base_offset] as usize;
                            let high_key = keys[highbase + base + base_offset] as usize;
                            let low_concat = pdist[low_key];
                            let high_concat = pdist[high_key];

                            let low_past = read_errors[base + base_offset];
                            let high_past = read_errors[highbase + base + base_offset];

                            let low_err = ((low_concat & 0xffff) as u16).wrapping_add(low_past);
                            let high_err = ((high_concat & 0xffff) as u16).wrapping_add(high_past);
                            let succ = low + offset;
                            if low_err <= high_err {
                                write_errors[succ] = low_err;
                                history[succ] = 0;
                            } else {
                                write_errors[succ] = high_err;
                                history[succ] = 1;
                            }

                            let low_p1_err = ((low_concat >> 16) as u16).wrapping_add(low_past);
                            let high_p1_err = ((high_concat >> 16) as u16).wrapping_add(high_past);
                            let succ_p1 = succ + 1;
                            if low_p1_err <= high_p1_err {
                                write_errors[succ_p1] = low_p1_err;
                                history[succ_p1] = 0;
                            } else {
                                write_errors[succ_p1] = high_p1_err;
                                history[succ_p1] = 1;
                            }
                        }
                        low += 8;
                        high += 8;
                        base += 4;
                    }

                    self.history_buffer
                        .process_skip(write_errors, &mut writer, 1);
                    read_is_a = !read_is_a;
                }
            }
        }

        // 3. Tail
        for i in (sets - self.order + 1)..sets {
            if let Some(s) = soft {
                let sym = &s[i * self.rate..(i + 1) * self.rate];
                for j in 0..rate_states {
                    self.distances[j] = metric_soft_distance_linear(j as u32, sym, self.rate);
                }
            } else if let Some(ref mut r) = reader {
                let out = r.read(self.rate) as u32;
                for j in 0..rate_states {
                    self.distances[j] = metric_distance(j as u32, out);
                }
            }

            let (read_errors, write_errors) = if read_is_a {
                (&self.errors_a[..], &mut self.errors_b[..])
            } else {
                (&self.errors_b[..], &mut self.errors_a[..])
            };
            let history = self.history_buffer.current_slice_mut();
            let skip = 1usize << (self.order - (sets - i));
            let base_skip = skip >> 1;

            let mut low = 0usize;
            let mut high = highbit;
            let mut base = 0usize;
            while high < num_iter {
                let low_dist = self.distances[self.table[low] as usize];
                let high_dist = self.distances[self.table[high] as usize];
                let low_err = low_dist.wrapping_add(read_errors[base]);
                let high_err = high_dist.wrapping_add(read_errors[highbase + base]);
                if low_err < high_err {
                    write_errors[low] = low_err;
                    history[low] = 0;
                } else {
                    write_errors[low] = high_err;
                    history[low] = 1;
                }
                low += skip;
                high += skip;
                base += base_skip;
            }

            self.history_buffer
                .process_skip(write_errors, &mut writer, skip);
            read_is_a = !read_is_a;
        }

        self.history_buffer.flush(&mut writer);
        writer.length() as isize
    }

    pub fn decode_hard(
        &mut self,
        encoded: &[u8],
        num_encoded_bits: usize,
        msg: &mut [u8],
    ) -> isize {
        self.decode_impl(num_encoded_bits, Some(encoded), None, msg)
    }

    pub fn decode_soft(&mut self, soft: &[u8], num_encoded_bits: usize, msg: &mut [u8]) -> isize {
        self.decode_impl(num_encoded_bits, None, Some(soft), msg)
    }
}

// ---------------------------------------------------------------------------
// Reed-Solomon GF(2^8)
// ---------------------------------------------------------------------------

struct Field {
    exp: [u8; 512],
    log: [u8; 256],
}

impl Field {
    fn new(primitive_poly: u16) -> Self {
        let mut exp = [0u8; 512];
        let mut log = [0u8; 256];
        let mut element: u16 = 1;
        exp[0] = 1;
        log[0] = 0;
        for i in 1..512usize {
            element <<= 1;
            if element > 255 {
                element ^= primitive_poly;
            }
            exp[i] = element as u8;
            if i < 256 {
                log[element as usize] = i as u8;
            }
        }
        Self { exp, log }
    }

    #[inline]
    fn mul(&self, l: u8, r: u8) -> u8 {
        if l == 0 || r == 0 {
            return 0;
        }
        self.exp[(self.log[l as usize] as usize) + (self.log[r as usize] as usize)]
    }

    #[inline]
    fn div(&self, l: u8, r: u8) -> u8 {
        if l == 0 || r == 0 {
            return 0;
        }
        self.exp[255 + (self.log[l as usize] as usize) - (self.log[r as usize] as usize)]
    }

    #[inline]
    fn mul_log(&self, l: u8, r: u8) -> u8 {
        let res = (l as u16) + (r as u16);
        if res > 255 {
            (res - 255) as u8
        } else {
            res as u8
        }
    }

    #[inline]
    fn div_log(&self, l: u8, r: u8) -> u8 {
        let res = 255u16 + (l as u16) - (r as u16);
        if res > 255 {
            (res - 255) as u8
        } else {
            res as u8
        }
    }

    #[inline]
    fn mul_log_element(&self, l: u8, r: u8) -> u8 {
        self.exp[(l as usize) + (r as usize)]
    }

    #[inline]
    fn pow(&self, elem: u8, p: i32) -> u8 {
        let log = self.log[elem as usize] as i32;
        let mut m = (log * p) % 255;
        if m < 0 {
            m += 255;
        }
        self.exp[m as usize]
    }
}

fn poly_mul(
    field: &Field,
    l: &[u8],
    l_order: usize,
    r: &[u8],
    r_order: usize,
    res: &mut [u8],
    res_order: usize,
) {
    res[..=res_order].fill(0);
    for i in 0..=l_order {
        if i > res_order {
            continue;
        }
        let j_limit = r_order.min(res_order - i);
        for j in 0..=j_limit {
            res[i + j] ^= field.mul(l[i], r[j]);
        }
    }
}

fn poly_mod(
    field: &Field,
    dividend: &[u8],
    div_order: usize,
    divisor: &[u8],
    dsor_order: usize,
    rem: &mut [u8],
) {
    rem[..=div_order].copy_from_slice(&dividend[..=div_order]);
    let divisor_leading = field.log[divisor[dsor_order] as usize];
    for i in (1..=div_order).rev() {
        if i < dsor_order {
            break;
        }
        if rem[i] == 0 {
            continue;
        }
        let q_order = i - dsor_order;
        let q_coeff = field.div_log(field.log[rem[i] as usize], divisor_leading);
        for j in 0..=dsor_order {
            if divisor[j] == 0 {
                continue;
            }
            rem[j + q_order] ^= field.mul_log_element(field.log[divisor[j] as usize], q_coeff);
        }
    }
}

fn poly_eval_lut(field: &Field, coeff: &[u8], order: usize, val_exp: &[u8]) -> u8 {
    if val_exp[0] == 0 {
        return coeff[0];
    }
    let mut res = 0u8;
    for i in 0..=order {
        if coeff[i] != 0 {
            res ^= field.mul_log_element(field.log[coeff[i] as usize], val_exp[i]);
        }
    }
    res
}

fn build_exp_lut(field: &Field, val: u8, order: usize, out: &mut [u8]) {
    let mut val_exp = field.log[1];
    let val_log = field.log[val as usize];
    for i in 0..=order {
        if val == 0 {
            out[i] = 0;
        } else {
            out[i] = val_exp;
            val_exp = field.mul_log(val_exp, val_log);
        }
    }
}

fn poly_from_roots(
    field: &Field,
    roots: &[u8],
    out: &mut [u8],
    scratch0: &mut [u8],
    scratch1: &mut [u8],
) {
    let nroots = roots.len();
    scratch0[0] = roots[0];
    scratch0[1] = 1;
    let mut cur = 0usize;
    let mut l = [0u8; 2];
    l[1] = 1;
    for i in 1..nroots {
        l[0] = roots[i];
        let prev = cur;
        cur = 1 - cur;
        if prev == 0 {
            poly_mul(field, &l, 1, scratch0, i, scratch1, i + 1);
        } else {
            poly_mul(field, &l, 1, scratch1, i, scratch0, i + 1);
        }
    }
    let src = if cur == 0 {
        &scratch0[..=nroots]
    } else {
        &scratch1[..=nroots]
    };
    out[..=nroots].copy_from_slice(src);
}

pub struct ReedSolomon {
    field: Field,
    block_length: usize,
    min_distance: usize,
    message_length: usize,
    first_consecutive_root: u8,
    generator_root_gap: u8,
    generator: Vec<u8>,
    generator_root_exp: Vec<u8>, // min_distance * block_length
    element_exp: Vec<u8>,        // 256 * min_distance
    #[allow(dead_code)]
    gf_mul_lo: Vec<u8>, // 256 * 16: gf_mul(a, n)
    #[allow(dead_code)]
    gf_mul_hi: Vec<u8>, // 256 * 16: gf_mul(a, n << 4)
    #[allow(dead_code)]
    root_pow_t: Vec<u8>, // block_length * min_distance: alpha_k^i
    #[allow(dead_code)]
    elem_pow_t: Vec<u8>, // (min_distance + 1) * 256: x^j
    #[allow(dead_code)]
    gen_mul_table: Vec<u8>, // 256 * min_distance: gf_mul(fb, gen[k])
    #[allow(dead_code)]
    root_to_location: [u8; 256], // O(1) root -> error_location LUT
    // Reusable scratch buffers
    encoded_poly: Vec<u8>,
    encoded_rem: Vec<u8>,
    received_poly: Vec<u8>,
    syndromes: Vec<u8>,
    #[allow(dead_code)]
    syndrome_copy: Vec<u8>,
    #[allow(dead_code)]
    combined_locator: Vec<u8>,
    modified_syndromes: Vec<u8>,
    error_locator: Vec<u8>,
    error_locator_log: Vec<u8>,
    last_error_locator: Vec<u8>,
    erasure_locator: Vec<u8>,
    error_evaluator: Vec<u8>,
    error_locator_deriv: Vec<u8>,
    error_roots: Vec<u8>,
    error_vals: Vec<u8>,
    error_locations: Vec<u8>,
    scratch0: Vec<u8>,
    scratch1: Vec<u8>,
}

impl ReedSolomon {
    pub fn new(
        primitive_poly: u16,
        first_consecutive_root: u8,
        generator_root_gap: u8,
        num_roots: usize,
    ) -> Self {
        let field = Field::new(primitive_poly);
        let block_length = 255usize;
        let min_distance = num_roots;
        let message_length = block_length - min_distance;

        let mut generator_roots = vec![0u8; min_distance];
        for i in 0..min_distance {
            let exp_idx =
                ((generator_root_gap as usize) * (i + first_consecutive_root as usize)) % 255;
            generator_roots[i] = field.exp[exp_idx];
        }

        let mut generator = vec![0u8; min_distance + 1];
        let mut s0 = vec![0u8; min_distance + 1];
        let mut s1 = vec![0u8; min_distance + 1];
        poly_from_roots(&field, &generator_roots, &mut generator, &mut s0, &mut s1);

        let mut generator_root_exp = vec![0u8; min_distance * block_length];
        for i in 0..min_distance {
            build_exp_lut(
                &field,
                generator_roots[i],
                block_length - 1,
                &mut generator_root_exp[i * block_length..(i + 1) * block_length],
            );
        }

        let mut element_exp = vec![0u8; 256 * min_distance];
        for i in 0..256usize {
            build_exp_lut(
                &field,
                i as u8,
                min_distance - 1,
                &mut element_exp[i * min_distance..(i + 1) * min_distance],
            );
        }

        // Precompute nibble GF(2^8) multiplication tables (4 KB each) for vpshufb SIMD
        let mut gf_mul_lo = vec![0u8; 256 * 16];
        let mut gf_mul_hi = vec![0u8; 256 * 16];
        for a in 0..256usize {
            for n in 0..16usize {
                gf_mul_lo[a * 16 + n] = field.mul(a as u8, n as u8);
                gf_mul_hi[a * 16 + n] = field.mul(a as u8, (n << 4) as u8);
            }
        }

        // Precompute transposed generator root powers: root_pow_t[i * min_distance + k] = alpha_k^i
        let mut root_pow_t = vec![0u8; block_length * min_distance];
        for k in 0..min_distance {
            let mut cur = 1u8;
            let root = generator_roots[k];
            for i in 0..block_length {
                root_pow_t[i * min_distance + k] = cur;
                cur = field.mul(cur, root);
            }
        }

        // Precompute transposed element powers: elem_pow_t[j * 256 + x] = x^j
        let mut elem_pow_t = vec![0u8; (min_distance + 1) * 256];
        for x in 0..256usize {
            elem_pow_t[x] = 1;
            let mut cur = 1u8;
            for j in 1..=min_distance {
                cur = field.mul(cur, x as u8);
                elem_pow_t[j * 256 + x] = cur;
            }
        }

        // Precompute generator multiplication table for LFSR encoding: gen_mul_table[fb * d + k]
        let mut gen_mul_table = vec![0u8; 256 * min_distance];
        for fb in 0..256usize {
            for k in 0..min_distance {
                gen_mul_table[fb * min_distance + k] = field.mul(fb as u8, generator[k]);
            }
        }

        // Precompute O(1) root -> error location map (eliminates 256-iter % 255 search per root)
        let mut root_to_location = [0u8; 256];
        for root in 1..256usize {
            let loc = field.div(1, root as u8);
            for j in 0..256usize {
                if field.pow(j as u8, generator_root_gap as i32) == loc {
                    root_to_location[root] = field.log[j];
                    break;
                }
            }
        }

        Self {
            field,
            block_length,
            min_distance,
            message_length,
            first_consecutive_root,
            generator_root_gap,
            generator,
            generator_root_exp,
            element_exp,
            gf_mul_lo,
            gf_mul_hi,
            root_pow_t,
            elem_pow_t,
            gen_mul_table,
            root_to_location,
            encoded_poly: vec![0u8; block_length],
            encoded_rem: vec![0u8; block_length],
            received_poly: vec![0u8; block_length],
            syndromes: vec![0u8; min_distance],
            syndrome_copy: vec![0u8; min_distance],
            combined_locator: vec![0u8; min_distance + 1],
            modified_syndromes: vec![0u8; 2 * min_distance],
            error_locator: vec![0u8; min_distance + 1],
            error_locator_log: vec![0u8; min_distance + 1],
            last_error_locator: vec![0u8; min_distance + 1],
            erasure_locator: vec![0u8; min_distance + 1],
            error_evaluator: vec![0u8; min_distance],
            error_locator_deriv: vec![0u8; min_distance],
            error_roots: vec![0u8; 2 * min_distance],
            error_vals: vec![0u8; min_distance],
            error_locations: vec![0u8; min_distance],
            scratch0: vec![0u8; min_distance + 1],
            scratch1: vec![0u8; min_distance + 1],
        }
    }

    pub fn encode(&mut self, msg: &[u8], encoded: &mut [u8]) -> isize {
        let msg_length = msg.len();
        if msg_length > self.message_length {
            return -1;
        }
        #[cfg(feature = "rattle")]
        {
            match rattle_bridge::current_mode() {
                RattleMode::Opt if self.min_distance == 16 || self.min_distance == 32 => {
                    rattle_bridge::rs_encode_lfsr_opt(
                        msg,
                        &self.gen_mul_table,
                        self.min_distance,
                        encoded,
                    );
                    return self.block_length as isize;
                }
                RattleMode::Base | RattleMode::All => {
                    // Pure-Rust Bucket A backport: LFSR systematic RS encoder using precomputed gen_mul_table.
                    if self.min_distance == 16 || self.min_distance == 32 {
                        rs_encode_lfsr_rust(msg, &self.gen_mul_table, self.min_distance, encoded);
                        return self.block_length as isize;
                    }

                    let pad_length = self.message_length - msg_length;
                    let order = self.block_length - 1;
                    for i in 0..msg_length {
                        self.encoded_poly[order - (i + pad_length)] = msg[i];
                    }
                    for i in (order + 1 - pad_length)..self.block_length {
                        self.encoded_poly[i] = 0;
                    }
                    for i in 0..(self.block_length - self.message_length) {
                        self.encoded_poly[i] = 0;
                    }
                    rattle_bridge::rs_poly_mod_base(
                        &self.encoded_poly,
                        order,
                        &self.generator,
                        self.min_distance,
                        &self.field.exp,
                        &self.field.log,
                        &mut self.encoded_rem,
                    );
                    for i in 0..msg_length {
                        encoded[i] = self.encoded_poly[order - (i + pad_length)];
                    }
                    for i in 0..self.min_distance {
                        encoded[msg_length + i] = self.encoded_rem[self.min_distance - (i + 1)];
                    }
                    return self.block_length as isize;
                }
                _ => {}
            }
        }

        // Pure-Rust Bucket A backport: LFSR systematic RS encoder using precomputed gen_mul_table.
        if self.min_distance == 16 || self.min_distance == 32 {
            rs_encode_lfsr_rust(msg, &self.gen_mul_table, self.min_distance, encoded);
            return self.block_length as isize;
        }

        let pad_length = self.message_length - msg_length;
        let order = self.block_length - 1;

        for i in 0..msg_length {
            self.encoded_poly[order - (i + pad_length)] = msg[i];
        }
        for i in (order + 1 - pad_length)..self.block_length {
            self.encoded_poly[i] = 0;
        }
        for i in 0..(self.block_length - self.message_length) {
            self.encoded_poly[i] = 0;
        }

        poly_mod(
            &self.field,
            &self.encoded_poly,
            order,
            &self.generator,
            self.min_distance,
            &mut self.encoded_rem,
        );

        for i in 0..msg_length {
            encoded[i] = self.encoded_poly[order - (i + pad_length)];
        }
        for i in 0..self.min_distance {
            encoded[msg_length + i] = self.encoded_rem[self.min_distance - (i + 1)];
        }
        self.block_length as isize
    }

    fn find_syndromes(&mut self) -> bool {
        #[cfg(feature = "rattle")]
        {
            match rattle_bridge::current_mode() {
                RattleMode::Opt if self.min_distance == 16 || self.min_distance == 32 => {
                    return rattle_bridge::rs_syndromes_opt(
                        &self.received_poly,
                        &self.gf_mul_lo,
                        &self.gf_mul_hi,
                        &self.root_pow_t,
                        &mut self.syndromes,
                        self.block_length,
                        self.min_distance,
                    );
                }
                RattleMode::Base | RattleMode::All => {
                    return rattle_bridge::rs_syndromes_base(
                        &self.received_poly,
                        &self.field.exp,
                        &self.field.log,
                        &self.generator_root_exp,
                        &mut self.syndromes,
                        self.block_length,
                        self.min_distance,
                    );
                }
                _ => {}
            }
        }

        // Pure-Rust Bucket A backport: single-pass nibble-LUT SIMD syndrome evaluation.
        if self.min_distance == 16 || self.min_distance == 32 {
            return rs_syndromes_rust(
                &self.received_poly,
                &self.gf_mul_lo,
                &self.gf_mul_hi,
                &self.root_pow_t,
                &mut self.syndromes,
                self.block_length,
                self.min_distance,
            );
        }

        let mut all_zero = true;
        let bl = self.block_length;
        for i in 0..self.min_distance {
            let eval = poly_eval_lut(
                &self.field,
                &self.received_poly,
                bl - 1,
                &self.generator_root_exp[i * bl..(i + 1) * bl],
            );
            if eval != 0 {
                all_zero = false;
            }
            self.syndromes[i] = eval;
        }
        all_zero
    }

    fn find_error_locator(&mut self, num_erasures: usize) -> usize {
        let mut numerrors = 0usize;
        self.error_locator.fill(0);
        self.error_locator[0] = 1;
        let mut el_order = 0usize;

        self.last_error_locator.copy_from_slice(&self.error_locator);
        let mut last_el_order = 0usize;

        let mut last_discrepancy = 1u8;
        let mut delay_length = 1usize;

        for i in 0..(self.min_distance - num_erasures) {
            let mut discrepancy = self.syndromes[i];
            for j in 1..=numerrors {
                discrepancy ^= self.field.mul(self.error_locator[j], self.syndromes[i - j]);
            }
            if discrepancy == 0 {
                delay_length += 1;
                continue;
            }
            if 2 * numerrors <= i {
                for j in (0..=last_el_order).rev() {
                    let scaled = self.field.div(
                        self.field.mul(self.last_error_locator[j], discrepancy),
                        last_discrepancy,
                    );
                    self.last_error_locator[j + delay_length] = scaled;
                }
                for j in 0..delay_length {
                    self.last_error_locator[j] = 0;
                }
                for j in 0..=(last_el_order + delay_length) {
                    let temp = self.error_locator[j];
                    self.error_locator[j] ^= self.last_error_locator[j];
                    self.last_error_locator[j] = temp;
                }
                let temp_order = el_order;
                el_order = last_el_order + delay_length;
                last_el_order = temp_order;

                numerrors = i + 1 - numerrors;
                last_discrepancy = discrepancy;
                delay_length = 1;
            } else {
                for j in (0..=last_el_order).rev() {
                    let term = self.field.div(
                        self.field.mul(self.last_error_locator[j], discrepancy),
                        last_discrepancy,
                    );
                    self.error_locator[j + delay_length] ^= term;
                }
                if last_el_order + delay_length > el_order {
                    el_order = last_el_order + delay_length;
                }
                delay_length += 1;
            }
        }
        el_order
    }

    fn factorize_error_locator(&mut self, num_skip: usize, order: usize) -> bool {
        #[cfg(feature = "rattle")]
        {
            match rattle_bridge::current_mode() {
                RattleMode::Opt => {
                    let root = rattle_bridge::rs_chien_search_opt(
                        &self.error_locator,
                        order,
                        &self.gf_mul_lo,
                        &self.gf_mul_hi,
                        &self.elem_pow_t,
                        &mut self.error_roots,
                        num_skip,
                    );
                    return root == order + num_skip;
                }
                RattleMode::Base | RattleMode::All => {
                    let root = rattle_bridge::rs_chien_search_base(
                        &self.error_locator_log,
                        order,
                        &self.field.exp,
                        &self.element_exp,
                        self.min_distance,
                        &mut self.error_roots,
                        num_skip,
                    );
                    return root == order + num_skip;
                }
                RattleMode::Rust => {}
            }
        }

        // Pure-Rust Bucket A backport: 16-lane nibble-LUT SIMD Chien root search.
        let root = rs_chien_search_rust(
            &self.error_locator,
            order,
            &self.gf_mul_lo,
            &self.gf_mul_hi,
            &self.elem_pow_t,
            &mut self.error_roots,
            num_skip,
        );
        root == order + num_skip
    }

    fn find_error_locations(&mut self, num_errors: usize) {
        for i in 0..num_errors {
            let r = self.error_roots[i];
            if r != 0 {
                self.error_locations[i] = self.root_to_location[r as usize];
            }
        }
    }

    fn find_error_values(&mut self, el_order: usize) {
        let md = self.min_distance;
        poly_mul(
            &self.field,
            &self.error_locator,
            el_order,
            &self.syndromes,
            md - 1,
            &mut self.error_evaluator,
            md - 1,
        );
        let deriv_order = el_order - 1;
        self.error_locator_deriv[..=deriv_order].fill(0);
        for i in 0..=deriv_order {
            self.error_locator_deriv[i] = if (i + 1) % 2 == 1 {
                self.error_locator[i + 1]
            } else {
                0
            };
        }
        let fcr_m1 = (self.first_consecutive_root as i32) - 1;
        for i in 0..el_order {
            let root = self.error_roots[i];
            if root == 0 {
                continue;
            }
            let r_exp = &self.element_exp[(root as usize) * md..(root as usize + 1) * md];
            let num = poly_eval_lut(&self.field, &self.error_evaluator, md - 1, r_exp);
            let den = poly_eval_lut(&self.field, &self.error_locator_deriv, deriv_order, r_exp);
            self.error_vals[i] = self
                .field
                .mul(self.field.pow(root, fcr_m1), self.field.div(num, den));
        }
    }

    pub fn decode(&mut self, encoded: &[u8], msg: &mut [u8]) -> isize {
        let encoded_length = encoded.len();
        if encoded_length > self.block_length || encoded_length < self.min_distance {
            return -1;
        }
        let msg_length = encoded_length - self.min_distance;
        let pad_length = self.block_length - encoded_length;

        for i in 0..encoded_length {
            self.received_poly[i] = encoded[encoded_length - (i + 1)];
        }
        for i in 0..pad_length {
            self.received_poly[i + encoded_length] = 0;
        }

        if self.find_syndromes() {
            for i in 0..msg_length {
                msg[i] = self.received_poly[encoded_length - (i + 1)];
            }
            return msg_length as isize;
        }

        let el_order = self.find_error_locator(0);
        for i in 0..=el_order {
            self.error_locator_log[i] = self.field.log[self.error_locator[i] as usize];
        }
        if !self.factorize_error_locator(0, el_order) {
            return -1;
        }

        self.find_error_locations(el_order);
        self.find_error_values(el_order);

        for i in 0..el_order {
            let pos = self.error_locations[i] as usize;
            self.received_poly[pos] ^= self.error_vals[i];
        }
        for i in 0..msg_length {
            msg[i] = self.received_poly[encoded_length - (i + 1)];
        }
        msg_length as isize
    }

    pub fn decode_with_erasures(
        &mut self,
        encoded: &[u8],
        erasure_locations: &[u8],
        msg: &mut [u8],
    ) -> isize {
        let erasure_length = erasure_locations.len();
        if erasure_length == 0 {
            return self.decode(encoded, msg);
        }
        let encoded_length = encoded.len();
        if encoded_length > self.block_length
            || encoded_length < self.min_distance
            || erasure_length > self.min_distance
        {
            return -1;
        }
        let msg_length = encoded_length - self.min_distance;
        let pad_length = self.block_length - encoded_length;

        for i in 0..encoded_length {
            self.received_poly[i] = encoded[encoded_length - (i + 1)];
        }
        for i in 0..pad_length {
            self.received_poly[i + encoded_length] = 0;
        }

        for i in 0..erasure_length {
            self.error_locations[i] =
                (self.block_length - (erasure_locations[i] as usize + pad_length + 1)) as u8;
            let loc = self.field.pow(
                self.field.exp[self.error_locations[i] as usize],
                self.generator_root_gap as i32,
            );
            self.error_roots[i] = self.field.div(1, loc);
        }

        poly_from_roots(
            &self.field,
            &self.error_roots[..erasure_length],
            &mut self.erasure_locator,
            &mut self.scratch0,
            &mut self.scratch1,
        );

        if self.find_syndromes() {
            for i in 0..msg_length {
                msg[i] = self.received_poly[encoded_length - (i + 1)];
            }
            return msg_length as isize;
        }

        let md = self.min_distance;
        poly_mul(
            &self.field,
            &self.erasure_locator,
            erasure_length,
            &self.syndromes,
            md - 1,
            &mut self.modified_syndromes,
            md - 1,
        );

        self.syndrome_copy[..md].copy_from_slice(&self.syndromes[..md]);
        for i in erasure_length..md {
            self.syndromes[i - erasure_length] = self.modified_syndromes[i];
        }

        let el_order = self.find_error_locator(erasure_length);
        for i in 0..=el_order {
            self.error_locator_log[i] = self.field.log[self.error_locator[i] as usize];
        }
        if !self.factorize_error_locator(erasure_length, el_order) {
            return -1;
        }

        let total_order = el_order + erasure_length;
        poly_mul(
            &self.field,
            &self.erasure_locator,
            erasure_length,
            &self.error_locator,
            el_order,
            &mut self.combined_locator,
            total_order,
        );
        self.error_locator[..=total_order].copy_from_slice(&self.combined_locator[..=total_order]);

        self.find_error_locations(total_order);
        self.syndromes[..md].copy_from_slice(&self.syndrome_copy[..md]);
        self.find_error_values(total_order);

        for i in 0..total_order {
            let pos = self.error_locations[i] as usize;
            self.received_poly[pos] ^= self.error_vals[i];
        }
        for i in 0..msg_length {
            msg[i] = self.received_poly[encoded_length - (i + 1)];
        }
        msg_length as isize
    }
}

// ---------------------------------------------------------------------------
// Stage 5 Bucket A Pure-Rust Backport Kernels (zero Rattle dependency)
// ---------------------------------------------------------------------------

fn conv_encode_fast(
    msg: &[u8],
    rev_table: &[u8],
    rate: usize,
    order: usize,
    encoded: &mut [u8],
) -> usize {
    let shiftmask: usize = (1usize << order) - 1;
    let mut sr: usize = 0;
    let mut out_idx: usize = 0;

    if rate == 2 {
        for &byte in msg {
            let b = byte as usize;
            let mut acc: u32 = 0;
            sr = ((sr << 1) | ((b >> 7) & 1)) & shiftmask;
            acc = (acc << 2) | (rev_table[sr] as u32);
            sr = ((sr << 1) | ((b >> 6) & 1)) & shiftmask;
            acc = (acc << 2) | (rev_table[sr] as u32);
            sr = ((sr << 1) | ((b >> 5) & 1)) & shiftmask;
            acc = (acc << 2) | (rev_table[sr] as u32);
            sr = ((sr << 1) | ((b >> 4) & 1)) & shiftmask;
            acc = (acc << 2) | (rev_table[sr] as u32);
            sr = ((sr << 1) | ((b >> 3) & 1)) & shiftmask;
            acc = (acc << 2) | (rev_table[sr] as u32);
            sr = ((sr << 1) | ((b >> 2) & 1)) & shiftmask;
            acc = (acc << 2) | (rev_table[sr] as u32);
            sr = ((sr << 1) | ((b >> 1) & 1)) & shiftmask;
            acc = (acc << 2) | (rev_table[sr] as u32);
            sr = ((sr << 1) | (b & 1)) & shiftmask;
            acc = (acc << 2) | (rev_table[sr] as u32);

            encoded[out_idx] = ((acc >> 8) & 0xff) as u8;
            encoded[out_idx + 1] = (acc & 0xff) as u8;
            out_idx += 2;
        }
    } else {
        for &byte in msg {
            let b = byte as usize;
            let mut acc: u32 = 0;
            sr = ((sr << 1) | ((b >> 7) & 1)) & shiftmask;
            acc = (acc << 3) | (rev_table[sr] as u32);
            sr = ((sr << 1) | ((b >> 6) & 1)) & shiftmask;
            acc = (acc << 3) | (rev_table[sr] as u32);
            sr = ((sr << 1) | ((b >> 5) & 1)) & shiftmask;
            acc = (acc << 3) | (rev_table[sr] as u32);
            sr = ((sr << 1) | ((b >> 4) & 1)) & shiftmask;
            acc = (acc << 3) | (rev_table[sr] as u32);
            sr = ((sr << 1) | ((b >> 3) & 1)) & shiftmask;
            acc = (acc << 3) | (rev_table[sr] as u32);
            sr = ((sr << 1) | ((b >> 2) & 1)) & shiftmask;
            acc = (acc << 3) | (rev_table[sr] as u32);
            sr = ((sr << 1) | ((b >> 1) & 1)) & shiftmask;
            acc = (acc << 3) | (rev_table[sr] as u32);
            sr = ((sr << 1) | (b & 1)) & shiftmask;
            acc = (acc << 3) | (rev_table[sr] as u32);

            encoded[out_idx] = ((acc >> 16) & 0xff) as u8;
            encoded[out_idx + 1] = ((acc >> 8) & 0xff) as u8;
            encoded[out_idx + 2] = (acc & 0xff) as u8;
            out_idx += 3;
        }
    }

    let mut cur_byte: u8 = 0;
    let mut cur_len: usize = 0;
    for _ in 0..(order + 1) {
        sr = (sr << 1) & shiftmask;
        let out = rev_table[sr];
        for r in 0..rate {
            let bit = (out >> (rate - 1 - r)) & 1;
            cur_byte |= bit;
            cur_len += 1;
            if cur_len == 8 {
                encoded[out_idx] = cur_byte;
                out_idx += 1;
                cur_len = 0;
                cur_byte = 0;
            } else {
                cur_byte <<= 1;
            }
        }
    }
    if cur_len != 0 {
        encoded[out_idx] = cur_byte << (8 - cur_len);
    }
    rate * (8 * msg.len() + order + 1)
}

#[inline]
fn build_soft_r2_dist(s0: u8, s1: u8) -> [u16; 8] {
    let a0 = s0 as u16;
    let b0 = (255u8 - s0) as u16;
    let a1 = s1 as u16;
    let b1 = (255u8 - s1) as u16;
    [a0 + a1, b0 + a1, a0 + b1, b0 + b1, 0, 0, 0, 0]
}

#[inline]
fn build_soft_r3_dist(s0: u8, s1: u8, s2: u8) -> [u16; 8] {
    let a0 = s0 as u16;
    let b0 = (255u8 - s0) as u16;
    let a1 = s1 as u16;
    let b1 = (255u8 - s1) as u16;
    let a2 = s2 as u16;
    let b2 = (255u8 - s2) as u16;
    [
        a0 + a1 + a2,
        b0 + a1 + a2,
        a0 + b1 + a2,
        b0 + b1 + a2,
        a0 + a1 + b2,
        b0 + a1 + b2,
        a0 + b1 + b2,
        b0 + b1 + b2,
    ]
}

#[inline]
fn build_hard_dist(sym: u8, rate: usize) -> [u8; 16] {
    let b0 = sym & 1;
    let b1 = (sym >> 1) & 1;
    if rate == 2 {
        [
            b0 + b1,
            (1 - b0) + b1,
            b0 + (1 - b1),
            (1 - b0) + (1 - b1),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
    } else {
        let b2 = (sym >> 2) & 1;
        [
            b0 + b1 + b2,
            (1 - b0) + b1 + b2,
            b0 + (1 - b1) + b2,
            (1 - b0) + (1 - b1) + b2,
            b0 + b1 + (1 - b2),
            (1 - b0) + b1 + (1 - b2),
            b0 + (1 - b1) + (1 - b2),
            (1 - b0) + (1 - b1) + (1 - b2),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
    }
}

#[allow(clippy::too_many_arguments)]
fn viterbi_inner_k7_soft_rust(
    soft: &[u8],
    sym_b: &[u8],
    errors: &mut [u16],
    history: &mut [u8],
    rate: usize,
    hist_index: usize,
    cap: usize,
    steps: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        unsafe {
            viterbi_inner_k7_soft_avx2(soft, sym_b, errors, history, rate, hist_index, cap, steps);
        }
        return;
    }

    let mut tmp = [0u16; 64];
    let mut hidx = hist_index;
    for t in 0..steps {
        let dist = if rate == 2 {
            build_soft_r2_dist(soft[t * 2], soft[t * 2 + 1])
        } else {
            build_soft_r3_dist(soft[t * 3], soft[t * 3 + 1], soft[t * 3 + 2])
        };
        let hist_row = &mut history[hidx * 64..(hidx + 1) * 64];
        for s in 0..64 {
            let base = s >> 1;
            let lo_idx = (sym_b[2 * s] >> 1) as usize;
            let hi_idx = (sym_b[128 + 2 * s] >> 1) as usize;
            let low_err = errors[base].wrapping_add(dist[lo_idx]);
            let high_err = errors[32 + base].wrapping_add(dist[hi_idx]);
            if low_err <= high_err {
                tmp[s] = low_err;
                hist_row[s] = 0;
            } else {
                tmp[s] = high_err;
                hist_row[s] = 1;
            }
        }
        errors[..64].copy_from_slice(&tmp);
        hidx += 1;
        if hidx == cap {
            hidx = 0;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn viterbi_inner_k7_hard_rust(
    hard_syms: &[u8],
    sym_u8: &[u8],
    errors: &mut [u16],
    history: &mut [u8],
    rate: usize,
    hist_index: usize,
    cap: usize,
    steps: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        unsafe {
            viterbi_inner_k7_hard_avx2(
                hard_syms, sym_u8, errors, history, rate, hist_index, cap, steps,
            );
        }
        return;
    }

    let mut tmp = [0u16; 64];
    let mut hidx = hist_index;
    for t in 0..steps {
        let dist = build_hard_dist(hard_syms[t], rate);
        let hist_row = &mut history[hidx * 64..(hidx + 1) * 64];
        for s in 0..64 {
            let base = s >> 1;
            let low_err = errors[base].wrapping_add(dist[sym_u8[s] as usize] as u16);
            let high_err = errors[32 + base].wrapping_add(dist[sym_u8[64 + s] as usize] as u16);
            if low_err <= high_err {
                tmp[s] = low_err;
                hist_row[s] = 0;
            } else {
                tmp[s] = high_err;
                hist_row[s] = 1;
            }
        }
        errors[..64].copy_from_slice(&tmp);
        hidx += 1;
        if hidx == cap {
            hidx = 0;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn viterbi_inner_general_soft_rust(
    soft: &[u8],
    sym_b: &[u8],
    errors_a: &mut [u16],
    errors_b: &mut [u16],
    history: &mut [u8],
    rate: usize,
    highbit: usize,
    hist_index: usize,
    cap: usize,
    steps: usize,
    mut read_is_a: bool,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && highbit.is_multiple_of(32) {
        return unsafe {
            viterbi_inner_32_soft_avx2(
                soft, sym_b, errors_a, errors_b, history, rate, highbit, hist_index, cap, steps,
                read_is_a,
            )
        };
    }

    let highbase = highbit >> 1;
    let mut hidx = hist_index;
    for t in 0..steps {
        let dist = if rate == 2 {
            build_soft_r2_dist(soft[t * 2], soft[t * 2 + 1])
        } else {
            build_soft_r3_dist(soft[t * 3], soft[t * 3 + 1], soft[t * 3 + 2])
        };
        let (re, we) = if read_is_a {
            (&errors_a[..highbit], &mut errors_b[..highbit])
        } else {
            (&errors_b[..highbit], &mut errors_a[..highbit])
        };
        let hist_row = &mut history[hidx * highbit..(hidx + 1) * highbit];
        for s in 0..highbit {
            let base = s >> 1;
            let lo_idx = (sym_b[2 * s] >> 1) as usize;
            let hi_idx = (sym_b[2 * highbit + 2 * s] >> 1) as usize;
            let low_err = re[base].wrapping_add(dist[lo_idx]);
            let high_err = re[highbase + base].wrapping_add(dist[hi_idx]);
            if low_err <= high_err {
                we[s] = low_err;
                hist_row[s] = 0;
            } else {
                we[s] = high_err;
                hist_row[s] = 1;
            }
        }
        read_is_a = !read_is_a;
        hidx += 1;
        if hidx == cap {
            hidx = 0;
        }
    }
    read_is_a
}

#[allow(clippy::too_many_arguments)]
fn viterbi_inner_general_hard_rust(
    hard_syms: &[u8],
    low_sym: &[u8],
    high_sym: &[u8],
    errors_a: &mut [u16],
    errors_b: &mut [u16],
    history: &mut [u8],
    rate: usize,
    highbit: usize,
    hist_index: usize,
    cap: usize,
    steps: usize,
    mut read_is_a: bool,
) -> bool {
    let highbase = highbit >> 1;
    let mut hidx = hist_index;
    for t in 0..steps {
        let dist = build_hard_dist(hard_syms[t], rate);
        let (re, we) = if read_is_a {
            (&errors_a[..highbit], &mut errors_b[..highbit])
        } else {
            (&errors_b[..highbit], &mut errors_a[..highbit])
        };
        let hist_row = &mut history[hidx * highbit..(hidx + 1) * highbit];
        for s in 0..highbit {
            let base = s >> 1;
            let low_err = re[base].wrapping_add(dist[low_sym[s] as usize] as u16);
            let high_err = re[highbase + base].wrapping_add(dist[high_sym[s] as usize] as u16);
            if low_err <= high_err {
                we[s] = low_err;
                hist_row[s] = 0;
            } else {
                we[s] = high_err;
                hist_row[s] = 1;
            }
        }
        read_is_a = !read_is_a;
        hidx += 1;
        if hidx == cap {
            hidx = 0;
        }
    }
    read_is_a
}

fn viterbi_search_and_renorm_rust(distances: &mut [u16], n: usize, do_renorm: bool) -> usize {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && n.is_multiple_of(16) && n > 0 {
        return unsafe { viterbi_search_and_renorm_avx2(distances, n, do_renorm) };
    }

    let mut bestpath = 0usize;
    let mut min_val = u16::MAX;
    for (i, &d) in distances[..n].iter().enumerate() {
        if d < min_val {
            min_val = d;
            bestpath = i;
        }
    }
    if do_renorm {
        for d in &mut distances[..n] {
            *d = d.wrapping_sub(min_val);
        }
    }
    bestpath
}

fn rs_encode_lfsr_rust(msg: &[u8], gen_mul: &[u8], min_dist: usize, encoded: &mut [u8]) {
    let n = msg.len();
    encoded[..n].copy_from_slice(msg);

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && min_dist == 32 {
        unsafe {
            rs_encode_lfsr_32_avx2(msg, gen_mul, &mut encoded[n..n + 32]);
        }
        return;
    }

    let mut parity = [0u8; 32];
    for &m in msg {
        let fb = (m ^ parity[min_dist - 1]) as usize;
        let row = &gen_mul[fb * min_dist..(fb + 1) * min_dist];
        for k in (1..min_dist).rev() {
            parity[k] = parity[k - 1] ^ row[k];
        }
        parity[0] = row[0];
    }
    for i in 0..min_dist {
        encoded[n + i] = parity[min_dist - 1 - i];
    }
}

fn rs_syndromes_rust(
    received: &[u8],
    gf_mul_lo: &[u8],
    gf_mul_hi: &[u8],
    root_pow_t: &[u8],
    syndromes: &mut [u8],
    block_len: usize,
    min_dist: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("ssse3") {
        return unsafe {
            rs_syndromes_ssse3(
                received, gf_mul_lo, gf_mul_hi, root_pow_t, syndromes, block_len, min_dist,
            )
        };
    }

    syndromes[..min_dist].fill(0);
    for (i, &r_byte) in received[..block_len].iter().enumerate() {
        let off = (r_byte as usize) * 16;
        let lo = &gf_mul_lo[off..off + 16];
        let hi = &gf_mul_hi[off..off + 16];
        let row = &root_pow_t[i * min_dist..(i + 1) * min_dist];
        for k in 0..min_dist {
            let p = row[k];
            syndromes[k] ^= lo[(p & 0x0f) as usize] ^ hi[(p >> 4) as usize];
        }
    }
    syndromes[..min_dist].iter().all(|&s| s == 0)
}

fn rs_chien_search_rust(
    locator: &[u8],
    order: usize,
    gf_mul_lo: &[u8],
    gf_mul_hi: &[u8],
    elem_pow_t: &[u8],
    roots_out: &mut [u8],
    num_skip: usize,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("ssse3") {
        return unsafe {
            rs_chien_search_ssse3(
                locator, order, gf_mul_lo, gf_mul_hi, elem_pow_t, roots_out, num_skip,
            )
        };
    }

    roots_out[num_skip..num_skip + order].fill(0);
    let mut root = num_skip;
    for x in 0..256usize {
        let mut acc = locator[0];
        for j in 1..=order {
            let cj = locator[j] as usize;
            if cj != 0 {
                let p = elem_pow_t[j * 256 + x];
                acc ^= gf_mul_lo[cj * 16 + (p & 0x0f) as usize]
                    ^ gf_mul_hi[cj * 16 + (p >> 4) as usize];
            }
        }
        if acc == 0 {
            if root < roots_out.len() {
                roots_out[root] = x as u8;
            }
            root += 1;
        }
    }
    root
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn acs_16_avx2(
    low_past: std::arch::x86_64::__m256i,
    high_past: std::arch::x86_64::__m256i,
    low_d: std::arch::x86_64::__m256i,
    high_d: std::arch::x86_64::__m256i,
    ones: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m128i) {
    use std::arch::x86_64::*;
    let low_err = _mm256_add_epi16(low_past, low_d);
    let high_err = _mm256_add_epi16(high_past, high_d);
    let best = _mm256_min_epu16(low_err, high_err);
    let eq_low = _mm256_cmpeq_epi16(best, low_err);
    let hist_u16 = _mm256_add_epi16(eq_low, ones);
    let hist = _mm_packus_epi16(
        _mm256_castsi256_si128(hist_u16),
        _mm256_extracti128_si256::<1>(hist_u16),
    );
    (best, hist)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dup_u16x16_avx2(
    e: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::*;
    let t0 = _mm256_permute4x64_epi64::<0x50>(e);
    let t1 = _mm256_permute4x64_epi64::<0xFA>(e);
    (_mm256_unpacklo_epi16(t0, t0), _mm256_unpacklo_epi16(t1, t1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn viterbi_inner_k7_soft_avx2(
    soft: &[u8],
    sym_b: &[u8],
    errors: &mut [u16],
    history: &mut [u8],
    rate: usize,
    hist_index: usize,
    cap: usize,
    steps: usize,
) {
    use std::arch::x86_64::*;
    assert!(sym_b.len() >= 256);
    assert!(errors.len() >= 64);
    assert!(history.len() >= cap * 64);
    assert!(soft.len() >= steps * rate);

    let err_ptr = errors.as_mut_ptr() as *mut __m256i;
    let mut e0 = _mm256_loadu_si256(err_ptr);
    let mut e1 = _mm256_loadu_si256(err_ptr.add(1));
    let mut e2 = _mm256_loadu_si256(err_ptr.add(2));
    let mut e3 = _mm256_loadu_si256(err_ptr.add(3));

    let sb_ptr = sym_b.as_ptr() as *const __m256i;
    let sl0 = _mm256_loadu_si256(sb_ptr);
    let sl1 = _mm256_loadu_si256(sb_ptr.add(1));
    let sl2 = _mm256_loadu_si256(sb_ptr.add(2));
    let sl3 = _mm256_loadu_si256(sb_ptr.add(3));
    let sh0 = _mm256_loadu_si256(sb_ptr.add(4));
    let sh1 = _mm256_loadu_si256(sb_ptr.add(5));
    let sh2 = _mm256_loadu_si256(sb_ptr.add(6));
    let sh3 = _mm256_loadu_si256(sb_ptr.add(7));
    let ones = _mm256_set1_epi16(1);

    let hist_base = history.as_mut_ptr();
    let mut hidx = hist_index;

    for t in 0..steps {
        let dist = if rate == 2 {
            build_soft_r2_dist(soft[t * 2], soft[t * 2 + 1])
        } else {
            build_soft_r3_dist(soft[t * 3], soft[t * 3 + 1], soft[t * 3 + 2])
        };
        let db128 = _mm_loadu_si128(dist.as_ptr() as *const __m128i);
        let db = _mm256_broadcastsi128_si256(db128);

        let (lp0, lp1) = dup_u16x16_avx2(e0);
        let (lp2, lp3) = dup_u16x16_avx2(e1);
        let (hp0, hp1) = dup_u16x16_avx2(e2);
        let (hp2, hp3) = dup_u16x16_avx2(e3);

        let (ne0, hb0) = acs_16_avx2(
            lp0,
            hp0,
            _mm256_shuffle_epi8(db, sl0),
            _mm256_shuffle_epi8(db, sh0),
            ones,
        );
        let (ne1, hb1) = acs_16_avx2(
            lp1,
            hp1,
            _mm256_shuffle_epi8(db, sl1),
            _mm256_shuffle_epi8(db, sh1),
            ones,
        );
        let (ne2, hb2) = acs_16_avx2(
            lp2,
            hp2,
            _mm256_shuffle_epi8(db, sl2),
            _mm256_shuffle_epi8(db, sh2),
            ones,
        );
        let (ne3, hb3) = acs_16_avx2(
            lp3,
            hp3,
            _mm256_shuffle_epi8(db, sl3),
            _mm256_shuffle_epi8(db, sh3),
            ones,
        );
        e0 = ne0;
        e1 = ne1;
        e2 = ne2;
        e3 = ne3;

        let hptr = hist_base.add(hidx * 64) as *mut __m128i;
        _mm_storeu_si128(hptr, hb0);
        _mm_storeu_si128(hptr.add(1), hb1);
        _mm_storeu_si128(hptr.add(2), hb2);
        _mm_storeu_si128(hptr.add(3), hb3);

        hidx += 1;
        if hidx == cap {
            hidx = 0;
        }
    }

    _mm256_storeu_si256(err_ptr, e0);
    _mm256_storeu_si256(err_ptr.add(1), e1);
    _mm256_storeu_si256(err_ptr.add(2), e2);
    _mm256_storeu_si256(err_ptr.add(3), e3);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn viterbi_inner_k7_hard_avx2(
    hard_syms: &[u8],
    sym_u8: &[u8],
    errors: &mut [u16],
    history: &mut [u8],
    rate: usize,
    hist_index: usize,
    cap: usize,
    steps: usize,
) {
    use std::arch::x86_64::*;
    assert!(sym_u8.len() >= 128);
    assert!(errors.len() >= 64);
    assert!(history.len() >= cap * 64);
    assert!(hard_syms.len() >= steps);

    let err_ptr = errors.as_mut_ptr() as *mut __m256i;
    let mut e0 = _mm256_loadu_si256(err_ptr);
    let mut e1 = _mm256_loadu_si256(err_ptr.add(1));
    let mut e2 = _mm256_loadu_si256(err_ptr.add(2));
    let mut e3 = _mm256_loadu_si256(err_ptr.add(3));

    let su_ptr = sym_u8.as_ptr() as *const __m128i;
    let ls0 = _mm_loadu_si128(su_ptr);
    let ls1 = _mm_loadu_si128(su_ptr.add(1));
    let ls2 = _mm_loadu_si128(su_ptr.add(2));
    let ls3 = _mm_loadu_si128(su_ptr.add(3));
    let hs0 = _mm_loadu_si128(su_ptr.add(4));
    let hs1 = _mm_loadu_si128(su_ptr.add(5));
    let hs2 = _mm_loadu_si128(su_ptr.add(6));
    let hs3 = _mm_loadu_si128(su_ptr.add(7));
    let ones = _mm256_set1_epi16(1);

    let hist_base = history.as_mut_ptr();
    let mut hidx = hist_index;

    for &sym in &hard_syms[..steps] {
        let dist = build_hard_dist(sym, rate);
        let d_tbl = _mm_loadu_si128(dist.as_ptr() as *const __m128i);

        let (lp0, lp1) = dup_u16x16_avx2(e0);
        let (lp2, lp3) = dup_u16x16_avx2(e1);
        let (hp0, hp1) = dup_u16x16_avx2(e2);
        let (hp2, hp3) = dup_u16x16_avx2(e3);

        let (ne0, hb0) = acs_16_avx2(
            lp0,
            hp0,
            _mm256_cvtepu8_epi16(_mm_shuffle_epi8(d_tbl, ls0)),
            _mm256_cvtepu8_epi16(_mm_shuffle_epi8(d_tbl, hs0)),
            ones,
        );
        let (ne1, hb1) = acs_16_avx2(
            lp1,
            hp1,
            _mm256_cvtepu8_epi16(_mm_shuffle_epi8(d_tbl, ls1)),
            _mm256_cvtepu8_epi16(_mm_shuffle_epi8(d_tbl, hs1)),
            ones,
        );
        let (ne2, hb2) = acs_16_avx2(
            lp2,
            hp2,
            _mm256_cvtepu8_epi16(_mm_shuffle_epi8(d_tbl, ls2)),
            _mm256_cvtepu8_epi16(_mm_shuffle_epi8(d_tbl, hs2)),
            ones,
        );
        let (ne3, hb3) = acs_16_avx2(
            lp3,
            hp3,
            _mm256_cvtepu8_epi16(_mm_shuffle_epi8(d_tbl, ls3)),
            _mm256_cvtepu8_epi16(_mm_shuffle_epi8(d_tbl, hs3)),
            ones,
        );
        e0 = ne0;
        e1 = ne1;
        e2 = ne2;
        e3 = ne3;

        let hptr = hist_base.add(hidx * 64) as *mut __m128i;
        _mm_storeu_si128(hptr, hb0);
        _mm_storeu_si128(hptr.add(1), hb1);
        _mm_storeu_si128(hptr.add(2), hb2);
        _mm_storeu_si128(hptr.add(3), hb3);

        hidx += 1;
        if hidx == cap {
            hidx = 0;
        }
    }

    _mm256_storeu_si256(err_ptr, e0);
    _mm256_storeu_si256(err_ptr.add(1), e1);
    _mm256_storeu_si256(err_ptr.add(2), e2);
    _mm256_storeu_si256(err_ptr.add(3), e3);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn viterbi_inner_32_soft_avx2(
    soft: &[u8],
    sym_b: &[u8],
    errors_a: &mut [u16],
    errors_b: &mut [u16],
    history: &mut [u8],
    rate: usize,
    highbit: usize,
    hist_index: usize,
    cap: usize,
    steps: usize,
    mut read_is_a: bool,
) -> bool {
    use std::arch::x86_64::*;
    assert!(highbit.is_multiple_of(32));
    assert!(sym_b.len() >= 4 * highbit);
    assert!(errors_a.len() >= highbit);
    assert!(errors_b.len() >= highbit);
    assert!(history.len() >= cap * highbit);
    assert!(soft.len() >= steps * rate);

    let highbase = highbit >> 1;
    let ones = _mm256_set1_epi16(1);
    let sb_base = sym_b.as_ptr();
    let hist_base = history.as_mut_ptr();
    let mut hidx = hist_index;

    for t in 0..steps {
        let dist = if rate == 2 {
            build_soft_r2_dist(soft[t * 2], soft[t * 2 + 1])
        } else {
            build_soft_r3_dist(soft[t * 3], soft[t * 3 + 1], soft[t * 3 + 2])
        };
        let db128 = _mm_loadu_si128(dist.as_ptr() as *const __m128i);
        let db = _mm256_broadcastsi128_si256(db128);

        let (re_ptr, we_ptr) = if read_is_a {
            (errors_a.as_ptr(), errors_b.as_mut_ptr())
        } else {
            (errors_b.as_ptr(), errors_a.as_mut_ptr())
        };
        let hrow = hist_base.add(hidx * highbit);

        let mut s = 0usize;
        while s < highbit {
            let base = s >> 1;
            let p_lo = _mm256_loadu_si256(re_ptr.add(base) as *const __m256i);
            let p_hi = _mm256_loadu_si256(re_ptr.add(highbase + base) as *const __m256i);
            let (lp0, lp1) = dup_u16x16_avx2(p_lo);
            let (hp0, hp1) = dup_u16x16_avx2(p_hi);

            let sb = s * 2;
            let sl0 = _mm256_loadu_si256(sb_base.add(sb) as *const __m256i);
            let sh0 = _mm256_loadu_si256(sb_base.add(2 * highbit + sb) as *const __m256i);
            let (b0, hb0) = acs_16_avx2(
                lp0,
                hp0,
                _mm256_shuffle_epi8(db, sl0),
                _mm256_shuffle_epi8(db, sh0),
                ones,
            );

            let sl1 = _mm256_loadu_si256(sb_base.add(sb + 32) as *const __m256i);
            let sh1 = _mm256_loadu_si256(sb_base.add(2 * highbit + sb + 32) as *const __m256i);
            let (b1, hb1) = acs_16_avx2(
                lp1,
                hp1,
                _mm256_shuffle_epi8(db, sl1),
                _mm256_shuffle_epi8(db, sh1),
                ones,
            );

            _mm256_storeu_si256(we_ptr.add(s) as *mut __m256i, b0);
            _mm256_storeu_si256(we_ptr.add(s + 16) as *mut __m256i, b1);
            _mm_storeu_si128(hrow.add(s) as *mut __m128i, hb0);
            _mm_storeu_si128(hrow.add(s + 16) as *mut __m128i, hb1);
            s += 32;
        }
        read_is_a = !read_is_a;
        hidx += 1;
        if hidx == cap {
            hidx = 0;
        }
    }
    read_is_a
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn viterbi_search_and_renorm_avx2(
    distances: &mut [u16],
    n: usize,
    do_renorm: bool,
) -> usize {
    use std::arch::x86_64::*;
    assert!(n > 0 && n.is_multiple_of(16) && distances.len() >= n);
    let ptr = distances.as_mut_ptr();
    let mut min_v = _mm256_set1_epi16(-1i16);
    let mut i = 0usize;
    while i < n {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        min_v = _mm256_min_epu16(min_v, v);
        i += 16;
    }
    let lo128 = _mm256_castsi256_si128(min_v);
    let hi128 = _mm256_extracti128_si256::<1>(min_v);
    let m128 = _mm_min_epu16(lo128, hi128);
    let ph = _mm_minpos_epu16(m128);
    let min_val = _mm_extract_epi16::<0>(ph) as u16;
    let min_splat = _mm256_set1_epi16(min_val as i16);

    let mut bestpath = 0usize;
    let mut found = false;
    let mut j = 0usize;
    while j < n {
        let v = _mm256_loadu_si256(ptr.add(j) as *const __m256i);
        if !found {
            let eq = _mm256_cmpeq_epi16(v, min_splat);
            let mask = _mm256_movemask_epi8(eq) as u32;
            if mask != 0 {
                bestpath = j + (mask.trailing_zeros() as usize >> 1);
                found = true;
            }
        }
        if do_renorm {
            _mm256_storeu_si256(ptr.add(j) as *mut __m256i, _mm256_sub_epi16(v, min_splat));
        }
        j += 16;
    }
    bestpath
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rs_encode_lfsr_32_avx2(msg: &[u8], gen_mul: &[u8], parity_out: &mut [u8]) {
    use std::arch::x86_64::*;
    assert!(gen_mul.len() >= 256 * 32);
    assert!(parity_out.len() >= 32);
    let gm_ptr = gen_mul.as_ptr();
    let mut lo = _mm_setzero_si128();
    let mut hi = _mm_setzero_si128();
    for &m in msg {
        let top = _mm_extract_epi8::<15>(hi) as u8;
        let fb = (m ^ top) as usize;
        let gptr = gm_ptr.add(fb * 32) as *const __m128i;
        let glo = _mm_loadu_si128(gptr);
        let ghi = _mm_loadu_si128(gptr.add(1));
        let new_hi = _mm_xor_si128(_mm_alignr_epi8::<15>(hi, lo), ghi);
        let new_lo = _mm_xor_si128(_mm_slli_si128::<1>(lo), glo);
        lo = new_lo;
        hi = new_hi;
    }
    let rev = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    let out_ptr = parity_out.as_mut_ptr() as *mut __m128i;
    _mm_storeu_si128(out_ptr, _mm_shuffle_epi8(hi, rev));
    _mm_storeu_si128(out_ptr.add(1), _mm_shuffle_epi8(lo, rev));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn rs_syndromes_ssse3(
    received: &[u8],
    gf_mul_lo: &[u8],
    gf_mul_hi: &[u8],
    root_pow_t: &[u8],
    syndromes: &mut [u8],
    block_len: usize,
    min_dist: usize,
) -> bool {
    use std::arch::x86_64::*;
    assert!(gf_mul_lo.len() >= 4096 && gf_mul_hi.len() >= 4096);
    assert!(root_pow_t.len() >= block_len * min_dist && syndromes.len() >= min_dist);
    let mask0f = _mm_set1_epi8(0x0f);
    let lo_ptr = gf_mul_lo.as_ptr();
    let hi_ptr = gf_mul_hi.as_ptr();
    let rp_ptr = root_pow_t.as_ptr();

    if min_dist == 32 {
        let mut acc0 = _mm_setzero_si128();
        let mut acc1 = _mm_setzero_si128();
        for (i, &r) in received[..block_len].iter().enumerate() {
            let off = (r as usize) * 16;
            let tlo = _mm_loadu_si128(lo_ptr.add(off) as *const __m128i);
            let thi = _mm_loadu_si128(hi_ptr.add(off) as *const __m128i);
            let p0 = _mm_loadu_si128(rp_ptr.add(i * 32) as *const __m128i);
            let p1 = _mm_loadu_si128(rp_ptr.add(i * 32 + 16) as *const __m128i);
            let m0 = _mm_xor_si128(
                _mm_shuffle_epi8(tlo, _mm_and_si128(p0, mask0f)),
                _mm_shuffle_epi8(thi, _mm_and_si128(_mm_srli_epi16::<4>(p0), mask0f)),
            );
            let m1 = _mm_xor_si128(
                _mm_shuffle_epi8(tlo, _mm_and_si128(p1, mask0f)),
                _mm_shuffle_epi8(thi, _mm_and_si128(_mm_srli_epi16::<4>(p1), mask0f)),
            );
            acc0 = _mm_xor_si128(acc0, m0);
            acc1 = _mm_xor_si128(acc1, m1);
        }
        let sptr = syndromes.as_mut_ptr() as *mut __m128i;
        _mm_storeu_si128(sptr, acc0);
        _mm_storeu_si128(sptr.add(1), acc1);
        let comb = _mm_or_si128(acc0, acc1);
        _mm_movemask_epi8(_mm_cmpeq_epi8(comb, _mm_setzero_si128())) == 0xffff
    } else {
        let mut acc0 = _mm_setzero_si128();
        for (i, &r) in received[..block_len].iter().enumerate() {
            let off = (r as usize) * 16;
            let tlo = _mm_loadu_si128(lo_ptr.add(off) as *const __m128i);
            let thi = _mm_loadu_si128(hi_ptr.add(off) as *const __m128i);
            let p0 = _mm_loadu_si128(rp_ptr.add(i * 16) as *const __m128i);
            let m0 = _mm_xor_si128(
                _mm_shuffle_epi8(tlo, _mm_and_si128(p0, mask0f)),
                _mm_shuffle_epi8(thi, _mm_and_si128(_mm_srli_epi16::<4>(p0), mask0f)),
            );
            acc0 = _mm_xor_si128(acc0, m0);
        }
        _mm_storeu_si128(syndromes.as_mut_ptr() as *mut __m128i, acc0);
        _mm_movemask_epi8(_mm_cmpeq_epi8(acc0, _mm_setzero_si128())) == 0xffff
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn rs_chien_search_ssse3(
    locator: &[u8],
    order: usize,
    gf_mul_lo: &[u8],
    gf_mul_hi: &[u8],
    elem_pow_t: &[u8],
    roots_out: &mut [u8],
    num_skip: usize,
) -> usize {
    use std::arch::x86_64::*;
    assert!(locator.len() > order);
    assert!(gf_mul_lo.len() >= 4096 && gf_mul_hi.len() >= 4096);
    assert!(elem_pow_t.len() >= (order + 1) * 256);
    roots_out[num_skip..num_skip + order].fill(0);

    let mask0f = _mm_set1_epi8(0x0f);
    let zero = _mm_setzero_si128();
    let l0 = _mm_set1_epi8(locator[0] as i8);
    let lo_ptr = gf_mul_lo.as_ptr();
    let hi_ptr = gf_mul_hi.as_ptr();
    let ep_ptr = elem_pow_t.as_ptr();
    let mut root = num_skip;

    let mut blk = 0usize;
    while blk < 256 {
        let mut acc = l0;
        for (j, &cj_byte) in locator[1..=order].iter().enumerate() {
            let cj = cj_byte as usize;
            if cj != 0 {
                let off = cj * 16;
                let tlo = _mm_loadu_si128(lo_ptr.add(off) as *const __m128i);
                let thi = _mm_loadu_si128(hi_ptr.add(off) as *const __m128i);
                let xj = _mm_loadu_si128(ep_ptr.add((j + 1) * 256 + blk) as *const __m128i);
                let prod = _mm_xor_si128(
                    _mm_shuffle_epi8(tlo, _mm_and_si128(xj, mask0f)),
                    _mm_shuffle_epi8(thi, _mm_and_si128(_mm_srli_epi16::<4>(xj), mask0f)),
                );
                acc = _mm_xor_si128(acc, prod);
            }
        }
        let mut zmask = _mm_movemask_epi8(_mm_cmpeq_epi8(acc, zero)) as u32;
        while zmask != 0 {
            let lane = zmask.trailing_zeros() as usize;
            if root < roots_out.len() {
                roots_out[root] = (blk + lane) as u8;
            }
            root += 1;
            zmask &= zmask - 1;
        }
        blk += 16;
    }
    root
}
