//! Checks the safe API against digests of the C library's output, without needing
//! the C library. `scripts/check.sh` regenerates the digests and compares them.

use difftest::{Limits, Native, digest, transcript};

#[test]
fn matches_the_c_library() {
    let mut seeds = 0;
    for line in include_str!("golden.txt").lines() {
        let (seed, expected) = line.split_once(' ').expect("seed and digest");
        let seed = seed.parse().expect("decimal seed");
        let expected = u64::from_str_radix(expected, 16).expect("hexadecimal digest");
        let actual = transcript(&Native, seed, Limits { min_roots: 1 });
        assert_eq!(digest(&actual.bytes), expected, "seed {seed}");
        seeds += 1;
    }
    assert_eq!(seeds, 1000);
}
