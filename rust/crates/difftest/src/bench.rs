//! Times the same calls on two builds of the C ABI.

use crate::shared::SharedLibrary;
use difftest::Rng;
use libcorrect::convolutional as codes;
use std::ffi::c_void;
use std::hint::black_box;
use std::time::{Duration, Instant};

/// Rounds per workload. The builds alternate, so that drift affects both.
const ROUNDS: usize = 60;
const ROUND_TIME: Duration = Duration::from_millis(5);

/// One prepared call with its buffers.
struct Workload<'a> {
    call: Box<dyn FnMut() + 'a>,
    handle: *mut c_void,
    destroy: unsafe extern "C" fn(*mut c_void),
}

impl Drop for Workload<'_> {
    fn drop(&mut self) {
        // SAFETY: the handle is live, and the call that uses it cannot run again.
        unsafe { (self.destroy)(self.handle) }
    }
}

type Prepare = for<'a> fn(&'a SharedLibrary) -> Workload<'a>;

const WORKLOADS: [(&str, Prepare); 11] = [
    ("conv encode r1/2 K=7, 256 B", |lib| conv(lib, 7, &codes::R12_7, 256, Op::Encode)),
    ("conv encode r1/3 K=9, 256 B", |lib| conv(lib, 9, &codes::R13_9, 256, Op::Encode)),
    ("Viterbi hard r1/2 K=7, 256 B", |lib| conv(lib, 7, &codes::R12_7, 256, Op::Hard)),
    ("Viterbi soft r1/2 K=7, 256 B", |lib| conv(lib, 7, &codes::R12_7, 256, Op::Soft)),
    ("Viterbi soft r1/3 K=7, 256 B", |lib| conv(lib, 7, &codes::R13_7, 256, Op::Soft)),
    ("Viterbi soft r1/2 K=9, 128 B", |lib| conv(lib, 9, &codes::R12_9, 128, Op::Soft)),
    ("Viterbi soft r1/3 K=9, 1024 B", |lib| conv(lib, 9, &codes::R13_9, 1024, Op::Soft)),
    ("RS(255,223) encode", |lib| rs_encode(lib)),
    ("RS(255,223) decode, no errors", |lib| rs_decode(lib, 0, 0)),
    ("RS(255,223) decode, 16 errors", |lib| rs_decode(lib, 16, 0)),
    ("RS(255,223) decode, 8 errors + 16 erasures", |lib| rs_decode(lib, 8, 16)),
];

/// Prints the median time per call for both builds as tab-separated values.
pub fn run(reference: &SharedLibrary, subject: &SharedLibrary) {
    println!("workload\treference_us\tsubject_us\tspeedup");
    let mut logs = 0.0;
    for (name, prepare) in WORKLOADS {
        let mut timers = [reference, subject].map(|library| {
            let mut workload = prepare(library);
            // Warm up, and find how many calls fill a round.
            let mut calls = 1;
            while time(&mut workload, calls) < ROUND_TIME {
                calls *= 2;
            }
            (workload, calls, Vec::with_capacity(ROUNDS))
        });
        for _ in 0..ROUNDS {
            for (workload, calls, times) in &mut timers {
                times.push(time(workload, *calls).as_secs_f64() * 1e6 / *calls as f64);
            }
        }
        let [reference, subject] = timers.map(|(_, _, mut times)| {
            times.sort_by(f64::total_cmp);
            times[ROUNDS / 2]
        });
        logs += (reference / subject).ln();
        println!("{name}\t{reference:.3}\t{subject:.4}\t{:.1}", reference / subject);
    }
    println!("geometric mean\t\t\t{:.1}", (logs / WORKLOADS.len() as f64).exp());
}

fn time(workload: &mut Workload<'_>, calls: usize) -> Duration {
    let start = Instant::now();
    for _ in 0..calls {
        (workload.call)();
    }
    start.elapsed()
}

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Encode,
    Hard,
    Soft,
}

/// Uses the `correct_convolutional_sse_*` functions, the fastest that C offers.
fn conv<'a>(
    library: &'a SharedLibrary,
    order: usize,
    polynomials: &[u16],
    len: usize,
    op: Op,
) -> Workload<'a> {
    let api = &library.conv_sse;
    let mut rng = Rng::new(1);
    let msg = rng.bytes(len);
    // SAFETY: the buffers have the lengths that the C API requires.
    unsafe {
        let handle = (api.create)(polynomials.len(), order, polynomials.as_ptr());
        let bits = (api.encode_len)(handle, len);
        let mut encoded = vec![0u8; bits.div_ceil(8)];
        (api.encode)(handle, msg.as_ptr(), len, encoded.as_mut_ptr());
        let mut out = vec![0u8; bits];
        let call: Box<dyn FnMut()> = match op {
            Op::Encode => Box::new(move || {
                black_box((api.encode)(handle, msg.as_ptr(), len, out.as_mut_ptr()));
            }),
            Op::Hard => {
                // Two percent of the bits are wrong.
                for _ in 0..bits / 50 {
                    let bit = rng.below(bits);
                    encoded[bit / 8] ^= 0x80 >> (bit % 8);
                }
                Box::new(move || {
                    let n = (api.decode)(handle, encoded.as_ptr(), bits, out.as_mut_ptr());
                    assert_eq!(n, len as isize);
                })
            }
            Op::Soft => {
                let soft: Vec<u8> = (0..bits)
                    .map(|bit| {
                        let sent = i64::from(encoded[bit / 8] >> (7 - bit % 8) & 1);
                        (64 + 128 * sent + rng.noise(40)).clamp(0, 255) as u8
                    })
                    .collect();
                Box::new(move || {
                    let n = (api.decode_soft)(handle, soft.as_ptr(), bits, out.as_mut_ptr());
                    assert_eq!(n, len as isize);
                })
            }
        };
        Workload { call, handle, destroy: api.destroy }
    }
}

fn rs_encode(library: &SharedLibrary) -> Workload<'_> {
    let api = &library.rs;
    let msg = Rng::new(1).bytes(223);
    // SAFETY: the buffers have the lengths that the C API requires.
    unsafe {
        let handle = (api.create)(libcorrect::reed_solomon::CCSDS, 1, 1, 32);
        let mut out = vec![0u8; 255];
        let call = Box::new(move || {
            black_box((api.encode)(handle, msg.as_ptr(), 223, out.as_mut_ptr()));
        });
        Workload { call, handle, destroy: api.destroy }
    }
}

fn rs_decode(library: &SharedLibrary, errors: usize, erasures: usize) -> Workload<'_> {
    let api = &library.rs;
    let mut rng = Rng::new(1);
    let msg = rng.bytes(223);
    // SAFETY: the buffers have the lengths that the C API requires.
    unsafe {
        let handle = (api.create)(libcorrect::reed_solomon::CCSDS, 1, 1, 32);
        let mut block = vec![0u8; 255];
        (api.encode)(handle, msg.as_ptr(), 223, block.as_mut_ptr());
        // 101 is coprime to 255, so these positions are distinct.
        let positions: Vec<u8> = (0..errors + erasures).map(|i| (i * 101 % 255) as u8).collect();
        for &position in &positions {
            block[usize::from(position)] ^= rng.range(1, 255) as u8;
        }
        let known = positions[..erasures].to_vec();
        let mut out = vec![0u8; 255];
        let call = Box::new(move || {
            let n = if known.is_empty() {
                (api.decode)(handle, block.as_ptr(), 255, out.as_mut_ptr())
            } else {
                (api.decode_with_erasures)(
                    handle,
                    block.as_ptr(),
                    255,
                    known.as_ptr(),
                    known.len(),
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(n, 223);
        });
        Workload { call, handle, destroy: api.destroy }
    }
}
