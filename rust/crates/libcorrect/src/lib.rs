//! Forward error correction in pure Rust, with no dependencies outside `std`.
//!
//! This is a rewrite of the C library [libcorrect]. It provides:
//!
//! - [`Convolutional`]: convolutional encoding, and hard- and soft-decision
//!   Viterbi decoding, for rates 1/2 to 1/8 and constraint lengths 2 to 16.
//! - [`ReedSolomon`]: errors-and-erasures Reed-Solomon over GF(2⁸) with block
//!   length 255, shortened blocks, and any primitive field polynomial.
//!
//! Outputs match the C library bit for bit, except where its behaviour is
//! undefined. The README lists those cases. SIMD kernels are selected at run
//! time and give the same results as the portable code.
//!
//! ```
//! use libcorrect::{Convolutional, ReedSolomon, convolutional, reed_solomon};
//!
//! let mut conv = Convolutional::new(7, &convolutional::R12_7)?;
//! let msg = b"hello, channel";
//! let mut encoded = vec![0; conv.encoded_bits(msg.len()).div_ceil(8)];
//! let bits = conv.encode(msg, &mut encoded)?;
//! encoded[3] ^= 0x10;
//! let mut decoded = [0; 14];
//! assert_eq!(conv.decode(&encoded, bits, &mut decoded)?, msg.len());
//! assert_eq!(&decoded, msg);
//!
//! let rs = ReedSolomon::new(reed_solomon::CCSDS, 1, 1, 32)?;
//! let mut block = [0; 14 + 32];
//! rs.encode(msg, &mut block)?;
//! block[0] ^= 0xff;
//! assert_eq!(rs.decode(&block, &mut decoded)?, msg.len());
//! assert_eq!(&decoded, msg);
//! # Ok::<(), libcorrect::Error>(())
//! ```
//!
//! [libcorrect]: https://github.com/quiet/libcorrect
#![deny(unsafe_op_in_unsafe_fn, missing_docs)]

mod aligned;
pub mod convolutional;
mod error;
pub mod reed_solomon;

pub use convolutional::Convolutional;
pub use error::Error;
pub use reed_solomon::ReedSolomon;
