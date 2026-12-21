//! Pure-Rust GEDK port of `quiet/libcorrect` (Convolutional Viterbi + Reed-Solomon GF(2^8)).

pub mod dsp;
#[cfg(feature = "rattle")]
pub mod rattle_bridge;
pub mod ui;
