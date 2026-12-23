//! Random workloads that run on any implementation of the library and produce a
//! transcript of everything it returned. Two implementations agree on a seed if
//! their transcripts are equal.

mod native;
mod rng;
mod workload;

pub use native::Native;
pub use rng::Rng;
pub use workload::{Limits, fec, transcript};

/// Everything an implementation returned for one seed.
#[derive(Default)]
pub struct Transcript {
    pub bytes: Vec<u8>,
    /// What produced the bytes from each offset on.
    calls: Vec<(usize, String)>,
}

impl Transcript {
    /// Starts the results of one call.
    fn call(&mut self, description: impl FnOnce() -> String) {
        self.calls.push((self.bytes.len(), description()));
    }

    fn record(&mut self, (result, bytes): (isize, Vec<u8>)) {
        self.bytes.extend((result as i64).to_le_bytes());
        self.bytes.extend(bytes);
    }

    /// Describes the first call whose results differ, if any do.
    pub fn first_difference(&self, other: &Self) -> Option<String> {
        if self.bytes == other.bytes {
            return None;
        }
        let same = self.bytes.iter().zip(&other.bytes).take_while(|(a, b)| a == b).count();
        let index = self.calls.partition_point(|&(start, _)| start <= same);
        let Some((start, call)) = index.checked_sub(1).map(|i| &self.calls[i]) else {
            return Some("before the first call".into());
        };
        let show = |t: &Self| {
            let end = t.bytes.len().min(start + 24);
            format!("{:02x?}", &t.bytes[*start..end])
        };
        Some(format!(
            "call {index}, {call}: byte {} of the result\n  expected {}\n  actual   {}",
            same - start,
            show(self),
            show(other)
        ))
    }
}

/// A convolutional codec under test.
pub trait Conv {
    /// Returns the length in bits and the encoded bytes.
    fn encode(&mut self, msg: &[u8]) -> (usize, Vec<u8>);
    /// Decodes `bits` packed bits, or that many soft symbols if `soft`.
    fn decode(&mut self, encoded: &[u8], bits: usize, soft: bool) -> (isize, Vec<u8>);
}

/// A Reed-Solomon codec under test.
pub trait Rs {
    fn encode(&mut self, msg: &[u8]) -> (isize, Vec<u8>);
    /// `None` uses the entry point without erasures.
    fn decode(&mut self, encoded: &[u8], erasures: Option<&[u8]>) -> (isize, Vec<u8>);
}

/// An implementation of the library.
pub trait Library {
    fn conv(&self, order: usize, polynomials: &[u16], long: bool) -> Option<Box<dyn Conv + '_>>;
    fn rs(&self, poly: u16, first_root: u8, gap: u8, num_roots: usize) -> Option<Box<dyn Rs + '_>>;
}

/// FNV-1a, for storing expected transcripts compactly.
pub fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}
