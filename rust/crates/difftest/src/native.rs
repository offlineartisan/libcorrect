use crate::{Conv, Library, Rs};
use libcorrect::convolutional::Traceback;
use libcorrect::{Convolutional, Error, ReedSolomon};

/// The safe Rust API, with results expressed the way the C API does.
pub struct Native;

fn output(result: Result<usize, Error>, mut msg: Vec<u8>) -> (isize, Vec<u8>) {
    let len = result.unwrap_or(0);
    msg.truncate(len);
    (result.map_or(-1, |len| len as isize), msg)
}

impl Conv for Convolutional {
    fn encode(&mut self, msg: &[u8]) -> (usize, Vec<u8>) {
        let mut encoded = vec![0; self.encoded_bits(msg.len()).div_ceil(8)];
        let bits = Convolutional::encode(self, msg, &mut encoded).expect("sized to fit");
        (bits, encoded)
    }

    fn decode(&mut self, encoded: &[u8], bits: usize, soft: bool) -> (isize, Vec<u8>) {
        let mut msg = vec![0; self.decoded_len(bits).unwrap_or(0)];
        let result = if soft {
            self.decode_soft(&encoded[..bits], &mut msg)
        } else {
            Convolutional::decode(self, encoded, bits, &mut msg)
        };
        output(result, msg)
    }
}

impl Rs for ReedSolomon {
    fn encode(&mut self, msg: &[u8]) -> (isize, Vec<u8>) {
        let mut encoded = vec![0; msg.len() + self.num_roots()];
        match ReedSolomon::encode(self, msg, &mut encoded) {
            Ok(_) => (255, encoded),
            Err(_) => (-1, vec![]),
        }
    }

    fn decode(&mut self, encoded: &[u8], erasures: Option<&[u8]>) -> (isize, Vec<u8>) {
        let mut msg = vec![0; encoded.len().saturating_sub(self.num_roots())];
        let result = self.decode_with_erasures(encoded, erasures.unwrap_or(&[]), &mut msg);
        output(result, msg)
    }
}

impl Library for Native {
    fn conv(&self, order: usize, polynomials: &[u16], long: bool) -> Option<Box<dyn Conv + '_>> {
        let traceback = if long { Traceback::Long } else { Traceback::Short };
        let conv = Convolutional::with_traceback(order, polynomials, traceback).ok()?;
        Some(Box::new(conv))
    }

    fn rs(&self, poly: u16, first_root: u8, gap: u8, num_roots: usize) -> Option<Box<dyn Rs + '_>> {
        Some(Box::new(ReedSolomon::new(poly, first_root, gap, num_roots).ok()?))
    }
}
