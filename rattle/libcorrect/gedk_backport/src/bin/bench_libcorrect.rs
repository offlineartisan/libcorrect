use std::env;
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use libcorrect_gedk::dsp::{
    Convolutional, ReedSolomon, CONV_R12_7_POLY, CONV_R12_9_POLY, CONV_R13_7_POLY, RS_POLY_CCSDS,
    RS_POLY_STD,
};

fn read_oracle(sub: &str, file: &str) -> Vec<u8> {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(sub)
        .join(file)
        .pipe_read()
}

trait PipeRead {
    fn pipe_read(self) -> Vec<u8>;
}
impl PipeRead for PathBuf {
    fn pipe_read(self) -> Vec<u8> {
        fs::read(&self).unwrap_or_else(|e| panic!("failed to read {}: {}", self.display(), e))
    }
}

fn bench_median_us<F: FnMut() -> u64>(warmup: usize, rounds: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        black_box(f());
    }
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..iters {
            acc = acc.wrapping_add(f());
        }
        let dt = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        black_box(acc);
        times.push(dt);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[times.len() / 2]
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let rounds: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(21);

    let msg256 = read_oracle("inputs", "conv_r12_k7_msg.bin");
    let enc_hard_k7 = read_oracle("inputs", "conv_r12_k7_enc_hard_noisy.bin");
    let soft_k7 = read_oracle("inputs", "conv_r12_k7_soft_noisy.bin");
    let soft_r13 = read_oracle("inputs", "conv_r13_k7_soft_noisy.bin");
    let soft_k9 = read_oracle("inputs", "conv_r12_k9_soft_noisy.bin");

    let rs_msg = read_oracle("inputs", "rs_255_223_std_msg.bin");
    let rs_corrupt = read_oracle("inputs", "rs_255_223_std_corrupt_err.bin");
    let rs_corrupt_er = read_oracle("inputs", "rs_255_223_std_corrupt_er.bin");
    let rs_erasures = read_oracle("inputs", "rs_255_223_std_erasures.bin");
    let rs_ccsds_corrupt = read_oracle("inputs", "rs_255_223_ccsds_corrupt_err.bin");

    let mut conv_k7 = Convolutional::new(2, 7, &CONV_R12_7_POLY);
    let mut conv_r13 = Convolutional::new(3, 7, &CONV_R13_7_POLY);
    let mut conv_k9 = Convolutional::new(2, 9, &CONV_R12_9_POLY);
    let mut rs_std = ReedSolomon::new(RS_POLY_STD, 1, 1, 32);
    let mut rs_ccsds = ReedSolomon::new(RS_POLY_CCSDS, 112, 11, 32);

    let mut enc_buf = vec![0u8; 514];
    let mut dec_buf = vec![0u8; 771];
    let mut rs_enc = vec![0u8; 255];
    let mut rs_dec = vec![0u8; 223];

    let t_conv_enc = bench_median_us(3, rounds, 200, || {
        let bits = conv_k7.encode(black_box(&msg256), black_box(&mut enc_buf));
        bits as u64 ^ enc_buf[0] as u64
    });

    let t_conv_hard_k7 = bench_median_us(3, rounds, 25, || {
        let n = conv_k7.decode_hard(black_box(&enc_hard_k7), 4112, black_box(&mut dec_buf));
        (n as u64) ^ dec_buf[0] as u64
    });

    let t_conv_soft_k7 = bench_median_us(3, rounds, 25, || {
        let n = conv_k7.decode_soft(black_box(&soft_k7), 4112, black_box(&mut dec_buf));
        (n as u64) ^ dec_buf[0] as u64
    });

    let t_conv_soft_r13 = bench_median_us(3, rounds, 20, || {
        let n = conv_r13.decode_soft(black_box(&soft_r13), 6168, black_box(&mut dec_buf));
        (n as u64) ^ dec_buf[0] as u64
    });

    let t_conv_soft_k9 = bench_median_us(3, rounds, 10, || {
        let n = conv_k9.decode_soft(black_box(&soft_k9), 2068, black_box(&mut dec_buf));
        (n as u64) ^ dec_buf[0] as u64
    });

    let t_rs_enc = bench_median_us(3, rounds, 200, || {
        let n = rs_std.encode(black_box(&rs_msg), black_box(&mut rs_enc));
        (n as u64) ^ rs_enc[254] as u64
    });

    let t_rs_dec_err = bench_median_us(3, rounds, 100, || {
        let n = rs_std.decode(black_box(&rs_corrupt), black_box(&mut rs_dec));
        (n as u64) ^ rs_dec[0] as u64
    });

    let t_rs_dec_er = bench_median_us(3, rounds, 100, || {
        let n = rs_std.decode_with_erasures(
            black_box(&rs_corrupt_er),
            black_box(&rs_erasures),
            black_box(&mut rs_dec),
        );
        (n as u64) ^ rs_dec[0] as u64
    });

    let t_rs_ccsds = bench_median_us(3, rounds, 100, || {
        let n = rs_ccsds.decode(black_box(&rs_ccsds_corrupt), black_box(&mut rs_dec));
        (n as u64) ^ rs_dec[0] as u64
    });

    let sum_us = t_conv_enc
        + t_conv_hard_k7
        + t_conv_soft_k7
        + t_conv_soft_r13
        + t_conv_soft_k9
        + t_rs_enc
        + t_rs_dec_err
        + t_rs_dec_er
        + t_rs_ccsds;

    println!("conv_encode_r12_k7_256B={t_conv_enc:.3}");
    println!("conv_decode_hard_r12_k7_256B={t_conv_hard_k7:.3}");
    println!("conv_decode_soft_r12_k7_256B={t_conv_soft_k7:.3}");
    println!("conv_decode_soft_r13_k7_256B={t_conv_soft_r13:.3}");
    println!("conv_decode_soft_r12_k9_128B={t_conv_soft_k9:.3}");
    println!("rs_encode_255_223={t_rs_enc:.3}");
    println!("rs_decode_255_223_16err={t_rs_dec_err:.3}");
    println!("rs_decode_255_223_16er_8err={t_rs_dec_er:.3}");
    println!("rs_decode_255_223_ccsds_16err={t_rs_ccsds:.3}");
    println!("end_to_end_sum={sum_us:.3}");
}
