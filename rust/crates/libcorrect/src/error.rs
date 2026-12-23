use std::fmt;

/// Why a codec could not be built, or why a block could not be coded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The code parameters are outside the supported range.
    InvalidParameters,
    /// The input is too long, too short, or not a whole number of symbols.
    InvalidLength,
    /// The output buffer cannot hold the result.
    OutputTooSmall,
    /// The block holds more errors than the code can correct.
    Uncorrectable,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidParameters => "code parameters are outside the supported range",
            Self::InvalidLength => "input length is not valid for this code",
            Self::OutputTooSmall => "output buffer is too small",
            Self::Uncorrectable => "block has more errors than the code can correct",
        })
    }
}

impl std::error::Error for Error {}
