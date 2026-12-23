//! Convolutional codes with Viterbi decoding.
//!
//! Polynomials are written with the newest message bit in the least significant
//! position, so a useful polynomial for constraint length `order` has bit
//! `order - 1` set. The first polynomial produces the first transmitted bit.

mod acs;
mod decode;
mod encode;
mod history;

use crate::Error;
use decode::Decoder;
use encode::Encoder;

/// Rate 1/2, constraint length 6.
pub const R12_6: [u16; 2] = [0o73, 0o61];
/// Rate 1/2, constraint length 7.
pub const R12_7: [u16; 2] = [0o161, 0o127];
/// Rate 1/2, constraint length 8.
pub const R12_8: [u16; 2] = [0o225, 0o373];
/// Rate 1/2, constraint length 9.
pub const R12_9: [u16; 2] = [0o767, 0o545];
/// Rate 1/3, constraint length 6.
pub const R13_6: [u16; 3] = [0o53, 0o75, 0o47];
/// Rate 1/3, constraint length 7.
pub const R13_7: [u16; 3] = [0o137, 0o153, 0o121];
/// Rate 1/3, constraint length 8.
pub const R13_8: [u16; 3] = [0o333, 0o257, 0o351];
/// Rate 1/3, constraint length 9.
pub const R13_9: [u16; 3] = [0o417, 0o627, 0o675];

/// How much path history the decoder keeps before it commits to output bits.
///
/// The two settings reproduce the two decoders of the C library. On noisy input
/// they can choose different paths, so their outputs are not interchangeable
/// when bit-exact results matter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Traceback {
    /// Decode `15 * order` bits per traceback, as `correct_convolutional_*` does.
    #[default]
    Short,
    /// Decode `100 * order` bits per traceback, as `correct_convolutional_sse_*`
    /// does. This spends less time on traceback and uses more memory.
    ///
    /// Path metrics are compared as signed 16-bit values, like the C code. That
    /// only affects soft decoding of codes whose metrics can pass 32767 between
    /// renormalisations, which no polynomial in this module does.
    Long,
}

/// The output symbol for every shift register value. Bit `j` of an entry is the
/// output of polynomial `j`.
struct Code {
    rate: usize,
    order: usize,
    table: Vec<u8>,
}

impl Code {
    /// Number of decoder states: the register without its oldest bit.
    fn states(&self) -> usize {
        1 << (self.order - 1)
    }
}

/// An encoder and Viterbi decoder for one convolutional code.
///
/// The decoder's working memory is allocated on the first decode. Later calls
/// do not allocate.
pub struct Convolutional {
    code: Code,
    encoder: Encoder,
    traceback: Traceback,
    decoder: Option<Decoder>,
}

impl Convolutional {
    /// Creates a codec with constraint length `order` and one polynomial per
    /// output bit, using [`Traceback::Short`].
    ///
    /// Returns [`Error::InvalidParameters`] unless there are 2 to 8 polynomials
    /// and `order` is between 2 and 16.
    pub fn new(order: usize, polynomials: &[u16]) -> Result<Self, Error> {
        Self::with_traceback(order, polynomials, Traceback::Short)
    }

    /// Like [`new`](Self::new), with an explicit traceback setting.
    pub fn with_traceback(
        order: usize,
        polynomials: &[u16],
        traceback: Traceback,
    ) -> Result<Self, Error> {
        let rate = polynomials.len();
        if !(2..=8).contains(&rate) || !(2..=16).contains(&order) {
            return Err(Error::InvalidParameters);
        }
        let symbol = |register: u32| {
            polynomials.iter().enumerate().fold(0, |out, (j, &poly)| {
                out | ((register & u32::from(poly)).count_ones() as u8 & 1) << j
            })
        };
        let code = Code { rate, order, table: (0..1 << order).map(symbol).collect() };
        Ok(Self { encoder: Encoder::new(&code), code, traceback, decoder: None })
    }

    /// Number of transmitted bits per message bit.
    pub fn rate(&self) -> usize {
        self.code.rate
    }

    /// Constraint length.
    pub fn order(&self) -> usize {
        self.code.order
    }

    /// Length in *bits* of the encoding of `msg_len` bytes, including the tail
    /// that returns the shift register to zero.
    pub fn encoded_bits(&self, msg_len: usize) -> usize {
        self.code.rate * (8 * msg_len + self.code.order + 1)
    }

    /// Encodes `msg` and returns the number of *bits* produced. Unused bits in
    /// the last byte are zero.
    pub fn encode(&self, msg: &[u8], encoded: &mut [u8]) -> Result<usize, Error> {
        let bits = self.encoded_bits(msg.len());
        let out = encoded.get_mut(..bits.div_ceil(8)).ok_or(Error::OutputTooSmall)?;
        self.encoder.encode(msg, out);
        Ok(bits)
    }

    /// Number of whole bytes produced by decoding `encoded_bits` bits.
    ///
    /// Returns [`Error::InvalidLength`] unless `encoded_bits` is a multiple of
    /// the rate and covers at least `order - 1` symbols.
    pub fn decoded_len(&self, encoded_bits: usize) -> Result<usize, Error> {
        let symbols = encoded_bits / self.code.rate;
        let warmup = self.code.order - 1;
        if !encoded_bits.is_multiple_of(self.code.rate) || symbols < warmup {
            return Err(Error::InvalidLength);
        }
        Ok((symbols - warmup).max(warmup) / 8)
    }

    /// Decodes `encoded_bits` hard-decision bits, packed most significant bit
    /// first. Returns the number of bytes written to `msg`.
    pub fn decode(
        &mut self,
        encoded: &[u8],
        encoded_bits: usize,
        msg: &mut [u8],
    ) -> Result<usize, Error> {
        let len = self.decoded_len(encoded_bits)?;
        let encoded = encoded.get(..encoded_bits.div_ceil(8)).ok_or(Error::InvalidLength)?;
        let msg = msg.get_mut(..len).ok_or(Error::OutputTooSmall)?;
        let symbols = encoded_bits / self.code.rate;
        self.decoder().decode_hard(encoded, symbols, msg);
        Ok(len)
    }

    /// Decodes soft symbols, one byte per transmitted bit: 0 is a certain zero,
    /// 255 a certain one, and 128 an erasure. Returns the number of bytes
    /// written to `msg`.
    pub fn decode_soft(&mut self, soft: &[u8], msg: &mut [u8]) -> Result<usize, Error> {
        let len = self.decoded_len(soft.len())?;
        let msg = msg.get_mut(..len).ok_or(Error::OutputTooSmall)?;
        self.decoder().decode_soft(soft, msg);
        Ok(len)
    }

    fn decoder(&mut self) -> &mut Decoder {
        self.decoder.get_or_insert_with(|| Decoder::new(&self.code, self.traceback))
    }
}
