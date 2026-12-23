//! Reed-Solomon codes over GF(2⁸) with block length 255.
//!
//! A codeword is the message followed by `num_roots` parity bytes. Shorter
//! messages are padded with virtual leading zeros that are not transmitted.

mod combine;
mod decode;
mod field;

use crate::Error;
use crate::aligned::AlignedBuf;
use combine::{Combiner, padded};
use decode::DecodeTables;
use field::Field;
use std::sync::OnceLock;

/// x⁸ + x⁴ + x³ + x² + 1, the most common choice.
pub const STANDARD: u16 = 0x11d;
/// x⁸ + x⁷ + x² + x + 1, used by CCSDS.
pub const CCSDS: u16 = 0x187;
/// Every primitive polynomial of degree 8 over GF(2).
pub const PRIMITIVE_POLYNOMIALS: [u16; 16] = [
    0x11d, 0x12b, 0x12d, 0x14d, 0x15f, 0x163, 0x165, 0x169, 0x171, 0x187, 0x18d, 0x1a9, 0x1c3,
    0x1cf, 0x1e7, 0x1f5,
];

const BLOCK_LEN: usize = 255;

/// An encoder and decoder for one Reed-Solomon code.
///
/// Decoding tables are built on the first decode. No method allocates after
/// that, and all of them take `&self`, so one codec can serve many threads.
pub struct ReedSolomon {
    field: Field,
    combiner: Combiner,
    num_roots: usize,
    first_root: u8,
    root_gap: u8,
    /// Roots of the generator polynomial.
    roots: Vec<u8>,
    /// Parity contributed by a unit in each message position, in output order.
    /// The position nearest the parity comes last.
    parity_rows: AlignedBuf<u8>,
    decode_tables: OnceLock<DecodeTables>,
}

impl ReedSolomon {
    /// Creates a codec for the field defined by `primitive_polynomial`.
    ///
    /// The generator polynomial has roots α^(`root_gap` · (`first_root` + i)) for
    /// i in 0..`num_roots`. Each block can carry `num_roots / 2` errors at unknown
    /// positions, or `num_roots` erasures at known ones.
    ///
    /// Returns [`Error::InvalidParameters`] if the polynomial is not primitive or
    /// `num_roots` is not between 1 and 254.
    pub fn new(
        primitive_polynomial: u16,
        first_root: u8,
        root_gap: u8,
        num_roots: usize,
    ) -> Result<Self, Error> {
        let field = Field::new(primitive_polynomial).ok_or(Error::InvalidParameters)?;
        if !(1..BLOCK_LEN).contains(&num_roots) {
            return Err(Error::InvalidParameters);
        }
        let roots: Vec<u8> = (0..num_roots)
            .map(|i| field.exp(usize::from(root_gap) * (i + usize::from(first_root))))
            .collect();
        let parity_rows = parity_rows(&field, &roots);
        Ok(Self {
            combiner: Combiner::new(&field),
            field,
            num_roots,
            first_root,
            root_gap,
            roots,
            parity_rows,
            decode_tables: OnceLock::new(),
        })
    }

    /// Number of parity bytes per block.
    pub fn num_roots(&self) -> usize {
        self.num_roots
    }

    /// Longest message that fits in a block.
    pub fn max_message_len(&self) -> usize {
        BLOCK_LEN - self.num_roots
    }

    /// Writes `msg` and then its parity to `encoded`, and returns the number of
    /// bytes written.
    pub fn encode(&self, msg: &[u8], encoded: &mut [u8]) -> Result<usize, Error> {
        let len = msg.len() + self.num_roots;
        let encoded = encoded.get_mut(..len).ok_or(Error::OutputTooSmall)?;
        let (body, parity) = encoded.split_at_mut(msg.len());
        self.parity(msg, parity)?;
        body.copy_from_slice(msg);
        Ok(len)
    }

    /// Writes the parity of `msg` to `parity`, which must hold exactly
    /// [`num_roots`](Self::num_roots) bytes.
    pub fn parity(&self, msg: &[u8], parity: &mut [u8]) -> Result<(), Error> {
        let skipped = self.max_message_len().checked_sub(msg.len()).ok_or(Error::InvalidLength)?;
        if parity.len() != self.num_roots {
            return Err(Error::OutputTooSmall);
        }
        let stride = padded(self.num_roots);
        let mut row = combine::Block::<256>::zeroed();
        self.combiner.combine(&mut row.0[..stride], &self.parity_rows[skipped * stride..], msg);
        parity.copy_from_slice(&row.0[..self.num_roots]);
        Ok(())
    }

    /// Corrects errors in a received block and writes its message to `msg`.
    /// Returns the message length.
    ///
    /// Returns [`Error::Uncorrectable`] if no valid correction exists. A block
    /// with too many errors can also decode to a wrong message, with a
    /// probability that falls quickly as `num_roots` grows.
    pub fn decode(&self, encoded: &[u8], msg: &mut [u8]) -> Result<usize, Error> {
        self.decode_with_erasures(encoded, &[], msg)
    }

    /// Like [`decode`](Self::decode), given the indices of bytes in `encoded`
    /// that are known to be unreliable.
    ///
    /// A block is correctable while `2 * errors + erasures` is at most
    /// `num_roots`. Returns [`Error::InvalidLength`] if there are more erasures
    /// than that alone.
    pub fn decode_with_erasures(
        &self,
        encoded: &[u8],
        erasures: &[u8],
        msg: &mut [u8],
    ) -> Result<usize, Error> {
        if encoded.len() > BLOCK_LEN || erasures.len() > self.num_roots {
            return Err(Error::InvalidLength);
        }
        let len = encoded.len().checked_sub(self.num_roots).ok_or(Error::InvalidLength)?;
        let msg = msg.get_mut(..len).ok_or(Error::OutputTooSmall)?;
        let tables = self.decode_tables.get_or_init(|| DecodeTables::new(self));
        self.correct(tables, encoded, erasures, msg)?;
        Ok(len)
    }
}

/// Remainders of x^(num_roots + i) modulo the generator, highest power first.
fn parity_rows(field: &Field, roots: &[u8]) -> AlignedBuf<u8> {
    let num_roots = roots.len();
    // Coefficients from high to low, without the leading one.
    let mut generator = vec![0; num_roots];
    for (degree, &root) in roots.iter().enumerate() {
        // Multiply by (x + root), treating the leading one as implicit.
        for i in (0..=degree).rev() {
            let above = if i == 0 { 1 } else { generator[i - 1] };
            generator[i] ^= field.mul(above, root);
        }
    }

    let stride = padded(num_roots);
    let mut rows = AlignedBuf::zeroed((BLOCK_LEN - num_roots) * stride);
    let mut remainder = generator.clone();
    for row in rows.chunks_exact_mut(stride).rev() {
        row[..num_roots].copy_from_slice(&remainder);
        // Multiply by x and reduce.
        let overflow = remainder[0];
        remainder.rotate_left(1);
        remainder[num_roots - 1] = 0;
        for (coefficient, &g) in remainder.iter_mut().zip(&generator) {
            *coefficient ^= field.mul(overflow, g);
        }
    }
    rows
}
