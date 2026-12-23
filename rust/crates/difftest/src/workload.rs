use crate::{Library, Rng, Transcript};
use libcorrect::convolutional as conv_codes;
use libcorrect::reed_solomon::PRIMITIVE_POLYNOMIALS;

/// Restricts workloads to inputs for which the reference is well defined.
#[derive(Clone, Copy)]
pub struct Limits {
    /// Smallest number of Reed-Solomon roots.
    ///
    /// The C decoder reads past an allocation when the error locator has degree
    /// `num_roots`. That takes `num_roots - 1` zero syndromes and then a nonzero
    /// one, so it is common for tiny codes and practically never happens from 5
    /// roots on.
    pub min_roots: usize,
}

/// Runs the workload for `seed` and records everything that `library` returns.
pub fn transcript(library: &dyn Library, seed: u64, limits: Limits) -> Transcript {
    let mut rng = Rng::new(seed);
    let mut out = Transcript::default();
    if rng.chance(2) {
        convolutional(library, &mut rng, &mut out);
    } else {
        reed_solomon(library, &mut rng, limits, &mut out);
    }
    out
}

fn convolutional(library: &dyn Library, rng: &mut Rng, out: &mut Transcript) {
    let long = rng.chance(2);
    let (order, polynomials) = convolutional_code(rng, long);
    let Some(mut conv) = library.conv(order, &polynomials, long) else {
        out.bytes.push(0);
        return;
    };

    // Large codes are slow in C.
    let max_len = if order > 12 { 60 } else { rng.pick(&[4, 40, 300, 1200]) };
    // The decoder keeps some state between calls, so use each one repeatedly.
    for _ in 0..rng.range(1, 6) {
        let msg_len = rng.range(1, max_len);
        let msg = message(rng, msg_len);
        let (mut bits, mut encoded) = conv.encode(&msg);
        out.call(|| format!("order {order} {polynomials:x?} long {long}: encode {msg_len}"));
        out.record((bits as isize, encoded.clone()));

        if rng.chance(8) {
            // Lose the end of the block.
            let symbols = bits / polynomials.len();
            bits = rng.range(order - 1, symbols) * polynomials.len();
        } else if rng.chance(16) {
            // Usually not a whole number of symbols.
            bits -= 1;
        }

        // The C hard decoder reads past the input for blocks shorter than this.
        let soft = bits < 2 * (order - 1) * polynomials.len() || rng.chance(2);
        if soft {
            encoded = soft_symbols(rng, &encoded, bits);
        } else {
            encoded.truncate(bits.div_ceil(8));
            match rng.below(4) {
                0 => {}
                1 => encoded = rng.bytes(encoded.len()),
                _ => {
                    let one_in = rng.range(4, 60);
                    for bit in 0..bits {
                        if rng.chance(one_in) {
                            encoded[bit / 8] ^= 0x80 >> (bit % 8);
                        }
                    }
                }
            }
        }
        out.call(|| {
            format!("order {order} {polynomials:x?} long {long}: decode {bits} soft {soft}")
        });
        out.record(conv.decode(&encoded, bits, soft));
    }
}

fn convolutional_code(rng: &mut Rng, long: bool) -> (usize, Vec<u16>) {
    if rng.chance(2) {
        let code = rng.below(8);
        let polynomials: &[u16] = match code {
            0 => &conv_codes::R12_6,
            1 => &conv_codes::R12_7,
            2 => &conv_codes::R12_8,
            3 => &conv_codes::R12_9,
            4 => &conv_codes::R13_6,
            5 => &conv_codes::R13_7,
            6 => &conv_codes::R13_8,
            _ => &conv_codes::R13_9,
        };
        return (6 + code % 4, polynomials.to_vec());
    }
    // The C decoders write out of bounds below these orders.
    let min_order = if long { 6 } else { 4 };
    let max_order = if rng.chance(10) { 16 } else { 11 };
    let order = rng.range(min_order, max_order);
    let rate = rng.range(2, 8);
    // Most random polynomials make poor codes, which give more ties and larger
    // metrics than good ones.
    let mask = ((1u32 << order) - 1) as u16;
    (order, (0..rate).map(|_| rng.next_u64() as u16 & mask).collect())
}

fn message(rng: &mut Rng, len: usize) -> Vec<u8> {
    match rng.below(6) {
        0 => vec![0; len],
        1 => vec![0xff; len],
        _ => rng.bytes(len),
    }
}

/// Turns packed bits into one byte per bit, as received over some channel.
fn soft_symbols(rng: &mut Rng, encoded: &[u8], bits: usize) -> Vec<u8> {
    let kind = rng.below(6);
    let sigma = rng.range(1, 160) as i64;
    let constant = rng.byte();
    (0..bits)
        .map(|bit| {
            let sent = i64::from(encoded[bit / 8] >> (7 - bit % 8) & 1) * 255;
            match kind {
                0 => sent as u8,
                1 => rng.byte(),
                2 => constant,
                // Hard extremes that are often wrong give the largest metrics.
                3 => (sent as u8) ^ if rng.chance(3) { 0xff } else { 0 },
                _ => ((sent - 128) / 2 + 128 + rng.noise(sigma)).clamp(0, 255) as u8,
            }
        })
        .collect()
}

fn reed_solomon(library: &dyn Library, rng: &mut Rng, limits: Limits, out: &mut Transcript) {
    let poly = rng.pick(&PRIMITIVE_POLYNOMIALS);
    let first_root = if rng.chance(2) { rng.below(3) as u8 } else { rng.byte() };
    let gap = if rng.chance(2) { 1 } else { rng.range(1, 255) as u8 };
    let num_roots = match rng.below(4) {
        0 => rng.pick(&[8, 16, 32, 64]),
        1 => rng.range(limits.min_roots, 254),
        _ => rng.range(limits.min_roots, 12),
    }
    .max(limits.min_roots);
    let Some(mut rs) = library.rs(poly, first_root, gap, num_roots) else {
        out.bytes.push(0);
        return;
    };

    let code = format!("poly {poly:#x} first {first_root} gap {gap} roots {num_roots}");
    // Other gaps repeat roots, and then error positions are not unique.
    let decodable = !gap.is_multiple_of(3) && !gap.is_multiple_of(5) && !gap.is_multiple_of(17);
    let max_len = 255 - num_roots;
    for _ in 0..rng.range(1, 6) {
        let len = if rng.chance(3) { max_len } else { rng.range(1, max_len) };
        let msg = message(rng, len);
        let (result, encoded) = rs.encode(&msg);
        out.call(|| format!("{code}: encode {len}"));
        out.record((result, encoded.clone()));
        if !decodable {
            continue;
        }
        for _ in 0..rng.range(1, 6) {
            let (block, erasures) = received_block(rng, &encoded, num_roots);
            out.call(|| format!("{code}: decode {} erasures {erasures:?}", block.len()));
            out.record(rs.decode(&block, erasures.as_deref()));
        }
    }
}

/// Damages a block. Returns it with the erasures to report, if any.
fn received_block(rng: &mut Rng, sent: &[u8], num_roots: usize) -> (Vec<u8>, Option<Vec<u8>>) {
    let mut block = sent.to_vec();
    let num_erasures = match rng.below(4) {
        0 => rng.range(0, num_roots),
        1 => rng.range(0, num_roots.min(4)),
        // One more than the decoder accepts.
        2 if rng.chance(8) => num_roots + 1,
        _ => 0,
    };
    let erasures: Vec<u8> = (0..num_erasures)
        .map(|_| {
            // Locations outside the block and repeated locations are allowed.
            let at = if rng.chance(200) { rng.below(255) } else { rng.below(block.len()) };
            if at < block.len() && !rng.chance(8) {
                block[at] = rng.byte();
            }
            at as u8
        })
        .collect();

    let capacity = num_roots.saturating_sub(num_erasures) / 2;
    let num_errors = match rng.below(8) {
        0 => 0,
        1 => rng.range(0, block.len()),
        2 | 3 => capacity + rng.range(0, 2),
        _ => rng.range(0, capacity),
    };
    for _ in 0..num_errors {
        let at = rng.below(block.len());
        block[at] ^= rng.range(1, 255) as u8;
    }
    let use_erasures = num_erasures > 0 || rng.chance(2);
    (block, use_erasures.then_some(erasures))
}

pub mod fec {
    //! Workloads for the libfec compatibility layer.

    use crate::{Rng, Transcript};
    use libcorrect::Convolutional;

    /// Polynomials of the four codes in the order used by [`Library::viterbi`].
    pub const CODES: [(usize, &[u16]); 4] = [
        (7, &[0o155, 0o117]),
        (9, &[0o657, 0o435]),
        (9, &[0o755, 0o633, 0o447]),
        (15, &[0o42631, 0o47245, 0o56507, 0o73363, 0o77267, 0o64537]),
    ];

    /// One call on a Viterbi decoder.
    pub enum Call {
        Init,
        Update(Vec<u8>),
        /// Asks for this many bits.
        Chainback(usize),
    }

    pub struct RsParams {
        pub poly: u16,
        pub first_root: u8,
        pub gap: u8,
        pub num_roots: usize,
        pub pad: usize,
    }

    /// An implementation of the libfec API.
    pub trait Library {
        /// Encodes `msg`, applies `damage` by exclusive or, and decodes in place.
        /// Returns the parity and the decoded block.
        fn rs(&self, params: &RsParams, msg: &[u8], damage: &[u8], erasures: &[i32]) -> Vec<u8>;
        /// Creates a decoder for `bits`, makes the calls, and returns the output of
        /// every chainback.
        fn viterbi(&self, code: usize, bits: usize, calls: &[Call]) -> Vec<u8>;
    }

    pub fn transcript(library: &dyn Library, seed: u64) -> Transcript {
        let mut rng = Rng::new(!seed);
        if rng.chance(2) { rs(library, &mut rng) } else { viterbi(library, &mut rng) }
    }

    fn rs(library: &dyn Library, rng: &mut Rng) -> Transcript {
        let num_roots = rng.range(5, 64);
        let pad = if rng.chance(2) { 0 } else { rng.range(0, 254 - num_roots) };
        let params = RsParams {
            poly: rng.pick(&libcorrect::reed_solomon::PRIMITIVE_POLYNOMIALS),
            first_root: rng.byte(),
            gap: rng.pick(&[1, 1, 11, 112]),
            num_roots,
            pad,
        };
        let block_len = 255 - pad;
        let msg = rng.bytes(block_len - num_roots);
        let mut damage = vec![0; block_len];
        // libfec counts the padding in erasure locations.
        let erasures: Vec<i32> = (0..rng.pick(&[0, 1, num_roots / 2]))
            .map(|_| {
                let at = rng.below(block_len);
                damage[at] = rng.byte();
                (at + pad) as i32
            })
            .collect();
        for _ in 0..rng.range(0, (num_roots - erasures.len()) / 2 + 1) {
            damage[rng.below(block_len)] = rng.byte();
        }
        let mut out = Transcript::default();
        out.call(|| format!("roots {num_roots} pad {pad} erasures {erasures:?}"));
        out.bytes = library.rs(&params, &msg, &damage, &erasures);
        out
    }

    fn viterbi(library: &dyn Library, rng: &mut Rng) -> Transcript {
        let code = if rng.chance(12) { 3 } else { rng.below(3) };
        let (order, polynomials) = CODES[code];
        let mut encoder = Convolutional::new(order, polynomials).expect("valid code");
        let bytes = rng.range(4, if code == 3 { 40 } else { 400 });
        let mut calls = vec![];
        for _ in 0..rng.range(1, 3) {
            calls.push(Call::Init);
            let msg = rng.bytes(bytes);
            let (bits, encoded) = crate::Conv::encode(&mut encoder, &msg);
            let sigma = rng.range(1, 120) as i64;
            // The encoder sends two symbols more than libfec's callers do.
            let bits = bits - 2 * polynomials.len();
            let soft = (0..bits).map(|bit| {
                let sent = i64::from(encoded[bit / 8] >> (7 - bit % 8) & 1);
                (64 + 128 * sent + rng.noise(sigma)).clamp(0, 255) as u8
            });
            calls.push(Call::Update(soft.collect()));
            for _ in 0..rng.range(1, 2) {
                calls.push(Call::Chainback(8 * rng.range(1, bytes)));
            }
        }
        let mut out = Transcript::default();
        out.call(|| format!("order {order} rate {} bytes {bytes}", polynomials.len()));
        out.bytes = library.viterbi(code, 8 * bytes, &calls);
        out
    }
}
