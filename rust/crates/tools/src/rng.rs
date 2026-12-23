use std::time::{SystemTime, UNIX_EPOCH};

/// SplitMix64. The searches need speed and independent streams, not secrecy.
pub struct Rng(u64);

impl Rng {
    pub fn from_time() -> Self {
        let elapsed = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        Self::new(elapsed.as_nanos() as u64)
    }

    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform on `0..bound`.
    pub fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }

    /// Uniform on 0..1.
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Two independent standard normal variables, by the polar method.
    pub fn normal_pair(&mut self) -> [f64; 2] {
        loop {
            let [u, v] = [2.0 * self.unit() - 1.0, 2.0 * self.unit() - 1.0];
            let s = u * u + v * v;
            if s > f64::EPSILON && s < 1.0 {
                let scale = (-2.0 * s.ln() / s).sqrt();
                return [u * scale, v * scale];
            }
        }
    }
}
