use crate::{Levels, Rng};
use libcorrect::{Convolutional, Error};

/// One message and the noise it meets on a BPSK channel with additive white
/// Gaussian noise. Comparing codes on the same message and noise needs far fewer
/// samples than giving each code its own.
pub struct Channel {
    msg: Vec<u8>,
    /// Standard normal noise for every level and transmitted bit.
    noise: [Vec<f32>; 4],
    /// Noise amplitude at each level, relative to the signal.
    sigmas: [f32; 4],
}

/// Buffers for scoring codes.
#[derive(Default)]
pub struct Score {
    encoded: Vec<u8>,
    soft: Vec<u8>,
    decoded: Vec<u8>,
}

impl Channel {
    /// Draws a message of `len` bytes for codes with this rate and order.
    pub fn new(rng: &mut Rng, len: usize, rate: usize, order: usize, levels: &Levels) -> Self {
        let bits = rate * (8 * len + order + 1);
        let noise = std::array::from_fn(|_| {
            let mut noise = Vec::with_capacity(bits + 1);
            while noise.len() < bits {
                noise.extend(rng.normal_pair().map(|z| z as f32));
            }
            noise
        });
        // Each message bit is spread over `rate` symbols, so Es/N0 = Eb/N0 / rate. For
        // unit amplitude the noise variance is 1 / (2 Es/N0).
        let sigmas = levels.map(|db| (rate as f64 / (2.0 * 10f64.powf(db / 10.0))).sqrt() as f32);
        Self { msg: (0..len).map(|_| rng.next_u64() as u8).collect(), noise, sigmas }
    }

    /// Sends the message through the channel and counts bit errors at each level.
    pub fn score(&self, conv: &mut Convolutional, score: &mut Score) -> Result<[u64; 4], Error> {
        let Score { encoded, soft, decoded } = score;
        encoded.resize(conv.encoded_bits(self.msg.len()).div_ceil(8), 0);
        decoded.resize(self.msg.len(), 0);
        let bits = conv.encode(&self.msg, encoded)?;
        let mut errors = [0; 4];
        for ((noise, sigma), errors) in self.noise.iter().zip(self.sigmas).zip(&mut errors) {
            soft.clear();
            soft.extend(noise[..bits].iter().enumerate().map(|(bit, z)| {
                let sent = if encoded[bit / 8] >> (7 - bit % 8) & 1 == 1 { 1.0 } else { -1.0 };
                // Conversion saturates at 0 and 255.
                (127.5 + 127.5 * (sent + sigma * z)) as u8
            }));
            conv.decode_soft(soft, decoded)?;
            *errors = bit_errors(&self.msg, decoded);
        }
        Ok(errors)
    }
}

/// Hamming distance in bits.
pub fn bit_errors(a: &[u8], b: &[u8]) -> u64 {
    a.iter().zip(b).map(|(a, b)| u64::from((a ^ b).count_ones())).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use libcorrect::convolutional::R12_7;

    #[test]
    fn noise_is_standard_normal() {
        let mut rng = Rng::new(1);
        let samples: Vec<f64> = (0..200_000).flat_map(|_| rng.normal_pair()).collect();
        let count = samples.len() as f64;
        let mean = samples.iter().sum::<f64>() / count;
        let variance = samples.iter().map(|z| z * z).sum::<f64>() / count - mean * mean;
        assert!(mean.abs() < 0.01, "mean {mean}");
        assert!((variance - 1.0).abs() < 0.01, "variance {variance}");
    }

    /// Compares with the published performance of this code: a bit error rate of
    /// about 1e-3 at 3 dB and 1e-5 at 4.2 dB with soft decisions.
    #[test]
    fn matches_theory_for_the_standard_code() {
        let levels = [6.0, 4.2, 3.0, 2.0];
        let mut conv = Convolutional::new(7, &R12_7).unwrap();
        let channel = Channel::new(&mut Rng::new(7), 200_000, 2, 7, &levels);
        let errors = channel.score(&mut conv, &mut Score::default()).unwrap();
        let rates = errors.map(|count| count as f64 / 1.6e6);
        assert_eq!(errors[0], 0);
        assert!((1e-6..5e-5).contains(&rates[1]), "{rates:?}");
        assert!((2e-4..2e-3).contains(&rates[2]), "{rates:?}");
        assert!((3e-3..3e-2).contains(&rates[3]), "{rates:?}");
    }
}
