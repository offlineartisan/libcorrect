//! Shared parts of the polynomial search tools: a channel simulator and a cost
//! function for convolutional codes.

mod channel;
mod rng;

pub use channel::{Channel, Score, bit_errors};
pub use rng::Rng;

use std::fmt;

/// Signal levels in dB (Eb/N0) at which codes are compared.
pub type Levels = [f64; 4];

/// Importance of the error count at each level. Errors at a high level are rare
/// and matter most.
const WEIGHTS: [f64; 4] = [8000.0, 400.0, 20.0, 1.0];

/// Longest message sent through the channel at once.
pub const MAX_BLOCK: usize = 16384;

/// The cost of a code that made `errors` bit errors at each level.
pub fn cost(errors: &[u64; 4]) -> f64 {
    errors.iter().zip(WEIGHTS).map(|(&count, weight)| count as f64 * weight).sum()
}

/// Formats polynomials in octal, the usual notation.
pub struct Octal<'a>(pub &'a [u16]);

impl fmt::Display for Octal<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|poly| write!(f, " {poly:06o}"))
    }
}

/// Formats bit error rates over `bytes` message bytes at each level.
pub struct Rates<'a> {
    pub errors: &'a [u64; 4],
    pub bytes: usize,
    pub levels: &'a Levels,
}

impl fmt::Display for Rates<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.errors.iter().zip(self.levels).try_for_each(|(&errors, level)| {
            write!(f, " {:.2e}@{level:.1}dB", errors as f64 / (8 * self.bytes) as f64)
        })
    }
}

/// Parses exactly `N` positive integers from the command line, or exits.
pub fn arguments<const N: usize>(usage: &str) -> [usize; N] {
    let args: Option<Vec<usize>> =
        std::env::args().skip(1).map(|arg| arg.parse().ok().filter(|&n| n > 0)).collect();
    args.and_then(|args| args.try_into().ok()).unwrap_or_else(|| fail(&format!("usage: {usage}")))
}

/// Prints a message and exits with an error.
pub fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(2)
}
