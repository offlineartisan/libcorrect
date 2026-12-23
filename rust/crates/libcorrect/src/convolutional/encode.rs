use super::Code;

/// Bytewise encoder.
///
/// Encoding is linear over GF(2), so the `8 * rate` bits emitted while one
/// message byte shifts in are the XOR of independent contributions from that
/// byte and the two before it. Two earlier bytes cover every order up to 16.
pub(super) struct Encoder {
    rate: usize,
    order: usize,
    /// `tables[age][byte]`: the contribution, left-aligned.
    tables: Box<[[u64; 256]; 3]>,
}

impl Encoder {
    pub(super) fn new(code: &Code) -> Self {
        let mask = (1 << code.order) - 1;
        let contribution = |age: usize, byte: usize| {
            let register = byte << (8 * age);
            let bits = (1..=8).fold(0u64, |bits, shift| {
                let window = (register << shift >> 8) & mask;
                // The first polynomial's bit is sent first.
                let symbol = code.table[window].reverse_bits() >> (8 - code.rate);
                bits << code.rate | u64::from(symbol)
            });
            bits << (64 - 8 * code.rate)
        };
        let mut tables = Box::new([[0; 256]; 3]);
        for (age, table) in tables.iter_mut().enumerate() {
            for (byte, entry) in table.iter_mut().enumerate() {
                *entry = contribution(age, byte);
            }
        }
        Self { rate: code.rate, order: code.order, tables }
    }

    /// `out` must be exactly the encoded length, rounded up to whole bytes.
    pub(super) fn encode(&self, msg: &[u8], out: &mut [u8]) {
        match self.rate {
            2 => self.encode_rate::<2>(msg, out),
            3 => self.encode_rate::<3>(msg, out),
            4 => self.encode_rate::<4>(msg, out),
            5 => self.encode_rate::<5>(msg, out),
            6 => self.encode_rate::<6>(msg, out),
            7 => self.encode_rate::<7>(msg, out),
            _ => self.encode_rate::<8>(msg, out),
        }
    }

    fn encode_rate<const RATE: usize>(&self, msg: &[u8], out: &mut [u8]) {
        let [t0, t1, t2] = &*self.tables;
        let (mut prev, mut prev2) = (0u8, 0u8);
        let mut step = |byte: u8| {
            let word = t0[usize::from(byte)] ^ t1[usize::from(prev)] ^ t2[usize::from(prev2)];
            (prev2, prev) = (prev, byte);
            word.to_be_bytes()
        };
        let (body, tail) = out.split_at_mut(RATE * msg.len());
        for (chunk, &byte) in body.as_chunks_mut::<RATE>().0.iter_mut().zip(msg) {
            chunk.copy_from_slice(&step(byte)[..RATE]);
        }
        // `order + 1` zero bits flush the register, after which it only emits zeros.
        debug_assert_eq!(tail.len(), (RATE * (self.order + 1)).div_ceil(8));
        for chunk in tail.chunks_mut(RATE) {
            chunk.copy_from_slice(&step(0)[..chunk.len()]);
        }
        // The C library shifts an incomplete last byte one place too far, which loses
        // its first bit. Receivers have to see the same bits from both libraries, so
        // this does it too.
        if !(RATE * (self.order + 1)).is_multiple_of(8)
            && let Some(last) = tail.last_mut()
        {
            *last <<= 1;
        }
    }
}
