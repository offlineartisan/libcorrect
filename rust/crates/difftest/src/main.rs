//! Loads two builds of the C ABI and checks that they behave identically.

mod bench;
mod shared;

use difftest::{Limits, Transcript, digest, fec, transcript};
use shared::SharedLibrary;
use std::env;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

const USAGE: &str = "\
usage: difftest check REFERENCE_DIR SUBJECT_DIR FIRST_SEED COUNT MIN_ROOTS
       difftest golden REFERENCE_DIR COUNT MIN_ROOTS
       difftest bench REFERENCE_DIR SUBJECT_DIR

The directories must contain libcorrect.so and libfec.so. MIN_ROOTS is the smallest
number of Reed-Solomon roots to test. Use 1 only with a reference whose decoder does
not read past `element_exp`.";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let number = |arg: &str| arg.parse::<u64>().unwrap_or_else(|_| panic!("not a number: {arg}"));
    match args[..] {
        ["check", reference, subject, first, count, min_roots] => {
            let limits = Limits { min_roots: number(min_roots) as usize };
            check(reference, subject, number(first), number(count), limits)
        }
        ["golden", reference, count, min_roots] => {
            let limits = Limits { min_roots: number(min_roots) as usize };
            let library = SharedLibrary::open(reference, false);
            for seed in 0..number(count) {
                println!("{seed} {:016x}", digest(&transcript(&library, seed, limits).bytes));
            }
            ExitCode::SUCCESS
        }
        ["bench", reference, subject] => {
            bench::run(&SharedLibrary::open(reference, false), &SharedLibrary::open(subject, true));
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!("{USAGE}");
            ExitCode::FAILURE
        }
    }
}

fn check(reference: &str, subject: &str, first: u64, count: u64, limits: Limits) -> ExitCode {
    let reference = SharedLibrary::open(reference, false);
    let subject = SharedLibrary::open(subject, true);
    let (next, bytes, failures) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    thread::scope(|scope| {
        for _ in 0..thread::available_parallelism().map_or(1, usize::from) {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= count {
                        return;
                    }
                    let seed = first + index;
                    let compare = |api: &str, expected: Transcript, actual: Transcript| {
                        bytes.fetch_add(expected.bytes.len() as u64, Ordering::Relaxed);
                        if let Some(difference) = expected.first_difference(&actual) {
                            println!("MISMATCH: {api} seed {seed}, {difference}");
                            failures.fetch_add(1, Ordering::Relaxed);
                        }
                    };
                    compare(
                        "correct",
                        transcript(&reference, seed, limits),
                        transcript(&subject, seed, limits),
                    );
                    compare(
                        "fec",
                        fec::transcript(&reference, seed),
                        fec::transcript(&subject, seed),
                    );
                }
            });
        }
    });
    let failures = failures.into_inner();
    println!("{count} seeds, {} bytes compared, {failures} mismatches", bytes.into_inner());
    if failures == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
