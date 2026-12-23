use super::combine::{Block, padded};
use super::field::Field;
use super::{BLOCK_LEN, ReedSolomon};
use crate::Error;
use crate::aligned::AlignedBuf;

/// Elements of the field.
const ELEMENTS: usize = 256;

/// Tables used only by the decoder.
pub(super) struct DecodeTables {
    /// Each generator root raised to each power below 255, one row per power,
    /// highest power first.
    syndrome_rows: AlignedBuf<u8>,
    /// Every field element raised to each power up to `num_roots`, one row per
    /// power.
    power_rows: AlignedBuf<u8>,
    /// For an error locator root, the power of x at which the error sits. Roots
    /// that match no position only arise when gcd(`root_gap`, 255) is not 1.
    positions: [Option<u8>; ELEMENTS],
    /// Each nonzero element raised to `first_root - 1`, from Forney's formula.
    magnitude_scale: [u8; ELEMENTS],
}

impl DecodeTables {
    pub(super) fn new(rs: &ReedSolomon) -> Self {
        let field = &rs.field;
        let stride = padded(rs.num_roots);
        let mut syndrome_rows = AlignedBuf::zeroed(BLOCK_LEN * stride);
        for (power, row) in syndrome_rows.chunks_exact_mut(stride).rev().enumerate() {
            for (entry, &root) in row.iter_mut().zip(&rs.roots) {
                *entry = field.pow(root, power);
            }
        }

        let mut power_rows = AlignedBuf::zeroed((rs.num_roots + 1) * ELEMENTS);
        for (power, row) in power_rows.as_chunks_mut::<ELEMENTS>().0.iter_mut().enumerate() {
            row[0] = u8::from(power == 0);
            for element in 1..=255u8 {
                row[usize::from(element)] = field.pow(element, power);
            }
        }

        let mut positions = [None; ELEMENTS];
        // If several positions share a root, the one whose element has the lowest
        // value wins, as in the C library. Position 0 (element 1) comes first.
        for element in (1..=255u8).rev() {
            let position = field.log(element);
            let root = locator_root(field, position, rs.root_gap);
            positions[usize::from(root)] = Some(position as u8);
        }

        let mut magnitude_scale = [0; ELEMENTS];
        let exponent = (usize::from(rs.first_root) + 254) % 255;
        for element in 1..=255u8 {
            magnitude_scale[usize::from(element)] = field.pow(element, exponent);
        }
        Self { syndrome_rows, power_rows, positions, magnitude_scale }
    }
}

/// The error locator root for an error in the coefficient of x^`position`.
fn locator_root(field: &Field, position: usize, root_gap: u8) -> u8 {
    field.div(1, field.exp(position * usize::from(root_gap)))
}

/// A locator polynomial, and its product with the syndrome polynomial.
///
/// The Berlekamp-Massey step applies the same row operation to both. Keeping the
/// product up to date turns each discrepancy into a table read, and leaves the
/// error evaluator behind when the algorithm ends.
struct Row {
    locator: Block<ELEMENTS>,
    product: Block<ELEMENTS>,
}

impl ReedSolomon {
    /// Decodes a block whose lengths have been checked.
    pub(super) fn correct(
        &self,
        tables: &DecodeTables,
        encoded: &[u8],
        erasures: &[u8],
        msg: &mut [u8],
    ) -> Result<(), Error> {
        let field = &self.field;
        let stride = padded(self.num_roots);

        let mut syndromes = Block::<ELEMENTS>::zeroed();
        let skipped = (BLOCK_LEN - encoded.len()) * stride;
        self.combiner.combine(
            &mut syndromes.0[..stride],
            &tables.syndrome_rows[skipped..],
            encoded,
        );
        if syndromes.0.iter().all(|&s| s == 0) {
            msg.copy_from_slice(&encoded[..msg.len()]);
            return Ok(());
        }

        // Fold the known erasure positions into the locator. Indices outside the
        // block wrap around like the C library's 8-bit arithmetic.
        let mut roots = Block::<ELEMENTS>::zeroed();
        let mut locator = Block::<ELEMENTS>::zeroed();
        locator.0[0] = 1;
        for (i, &erasure) in erasures.iter().enumerate() {
            let position = (encoded.len() as u8).wrapping_sub(erasure).wrapping_sub(1);
            let root = locator_root(field, usize::from(position), self.root_gap);
            roots.0[i] = root;
            // Multiply by (x + root).
            for j in (0..=i + 1).rev() {
                let below = if j == 0 { 0 } else { locator.0[j - 1] };
                locator.0[j] = field.mul(locator.0[j], root) ^ below;
            }
        }

        let (mut row, errors) = self.find_locator(&syndromes, &locator, erasures.len());

        // The error locator alone must split into distinct roots.
        let values = self.evaluate(tables, &row.locator.0[..=errors]);
        let mut found = erasures.len();
        for (root, _) in values.0.iter().enumerate().filter(|&(_, &value)| value == 0) {
            roots.0[found] = root as u8;
            found += 1;
        }
        let count = erasures.len() + errors;
        if found != count {
            return Err(Error::Uncorrectable);
        }
        if !erasures.is_empty() {
            row.locator = self.multiply(&locator.0[..=erasures.len()], &row.locator.0[..=errors]);
        }

        // Forney's formula: the error at root r is r^(first_root - 1) * Ω(r) / Λ'(r).
        let mut derivative = Block::<ELEMENTS>::zeroed();
        for power in (1..=count).step_by(2) {
            derivative.0[power - 1] = row.locator.0[power];
        }
        let evaluator = self.evaluate(tables, &row.product.0[..self.num_roots]);
        let derivative = self.evaluate(tables, &derivative.0[..count]);

        msg.copy_from_slice(&encoded[..msg.len()]);
        for &root in &roots.0[..count] {
            let position = tables.positions[usize::from(root)].ok_or(Error::Uncorrectable)?;
            let at = |values: &Block<ELEMENTS>| values.0[usize::from(root)];
            let magnitude = field.mul(
                tables.magnitude_scale[usize::from(root)],
                field.div(at(&evaluator), at(&derivative)),
            );
            // Positions count from the end of the block. Skip parity and padding.
            let index = (encoded.len() - 1).checked_sub(usize::from(position));
            if let Some(byte) = index.and_then(|index| msg.get_mut(index)) {
                *byte ^= magnitude;
            }
        }
        Ok(())
    }

    /// Runs Berlekamp-Massey and returns the error locator with its degree.
    ///
    /// The product starts as the syndromes times the erasure locator. It ends as
    /// the error evaluator for erasures and errors together.
    fn find_locator(
        &self,
        syndromes: &Block<ELEMENTS>,
        erasure_locator: &Block<ELEMENTS>,
        erasures: usize,
    ) -> (Row, usize) {
        let field = &self.field;
        let width = padded(self.num_roots + 1);
        let mut current = Row { locator: Block::zeroed(), product: Block::zeroed() };
        current.locator.0[0] = 1;
        if erasures == 0 {
            current.product.0.copy_from_slice(&syndromes.0);
        } else {
            current.product =
                self.multiply(&syndromes.0[..self.num_roots], &erasure_locator.0[..=erasures]);
            current.product.0[self.num_roots..].fill(0);
        }

        // The state before the last length change, multiplied by x once per step.
        // Moving the start of the window down multiplies without a copy.
        let mut previous = [Block::<{ 2 * ELEMENTS }>::zeroed(), Block::zeroed()];
        let mut window = ELEMENTS;
        previous[0].0[window..].copy_from_slice(&current.locator.0);
        previous[1].0[window..].copy_from_slice(&current.product.0);
        let mut previous_discrepancy = 1;
        let mut degree = 0;

        for step in 0..self.num_roots - erasures {
            window -= 1;
            let discrepancy = current.product.0[erasures + step];
            if discrepancy == 0 {
                continue;
            }
            let factor = [field.div(discrepancy, previous_discrepancy)];
            let shifted = |half: usize| &previous[half].0[window..][..width];
            if 2 * degree <= step {
                let old = [current.locator.0, current.product.0];
                self.combiner.combine(&mut current.locator.0[..width], shifted(0), &factor);
                self.combiner.combine(&mut current.product.0[..width], shifted(1), &factor);
                degree = step + 1 - degree;
                previous_discrepancy = discrepancy;
                window = ELEMENTS;
                for (previous, old) in previous.iter_mut().zip(&old) {
                    previous.0[..window].fill(0);
                    previous.0[window..].copy_from_slice(old);
                }
            } else {
                self.combiner.combine(&mut current.locator.0[..width], shifted(0), &factor);
                self.combiner.combine(&mut current.product.0[..width], shifted(1), &factor);
            }
        }
        (current, degree)
    }

    /// Evaluates a polynomial, given from low to high powers, at every element.
    fn evaluate(&self, tables: &DecodeTables, polynomial: &[u8]) -> Block<ELEMENTS> {
        let mut values = Block::zeroed();
        self.combiner.combine(&mut values.0, &tables.power_rows, polynomial);
        values
    }

    /// Multiplies two polynomials, dropping powers above 255.
    fn multiply(&self, a: &[u8], b: &[u8]) -> Block<ELEMENTS> {
        let mut product = Block::<ELEMENTS>::zeroed();
        for (i, &x) in a.iter().enumerate() {
            for (out, &y) in product.0[i..].iter_mut().zip(b) {
                *out ^= self.field.mul(x, y);
            }
        }
        product
    }
}
