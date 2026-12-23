//! Exhaustive search for the best convolutional code of a given shape.
//!
//! Every candidate starts in the running. Each round scores the remaining ones on
//! the same noisy messages, drops the worse half, and doubles the message length.

use correct_tools::{Channel, Levels, MAX_BLOCK, Octal, Rates, Rng, Score, arguments, cost, fail};
use libcorrect::Convolutional;
use libcorrect::convolutional::Traceback;
use std::sync::Mutex;
use std::thread;

const USAGE: &str = "conv_find_optim_poly RATE ORDER BYTES

RATE is the number of transmitted bits per message bit, ORDER the constraint length,
and BYTES the message length for the first round.";

/// Codes left when the search stops.
const WINNERS: usize = 20;
/// Message length after which the scores count as final.
const MAX_BYTES: usize = 50_000_000;
/// Limit on memory use. The number of codes grows as 2^(RATE * (ORDER - 2)).
const MAX_CODES: usize = 1 << 28;

struct Candidate {
    polynomials: Vec<u16>,
    errors: [u64; 4],
}

fn main() {
    let [rate, order, bytes] = arguments(USAGE);
    if !(2..=8).contains(&rate) || !(3..=16).contains(&order) {
        fail("RATE must be from 2 to 8, and ORDER from 3 to 16");
    }
    let levels: Levels = match order {
        ..=6 => [6.0, 5.5, 5.0, 4.5],
        7 => [5.5, 5.0, 4.5, 4.0],
        8 | 9 => [5.0, 4.5, 4.0, 3.5],
        _ => [4.5, 4.0, 3.5, 3.0],
    };

    let mut candidates = all_codes(rate, order);
    let mut rng = Rng::from_time();
    let mut bytes = bytes.min(MAX_BYTES);
    loop {
        run_round(&mut candidates, &mut rng, bytes, (rate, order), &levels);
        candidates.sort_by(|a, b| cost(&a.errors).total_cmp(&cost(&b.errors)));
        if candidates.len() <= WINNERS {
            break;
        }
        let keep = if bytes == MAX_BYTES { WINNERS } else { WINNERS.max(candidates.len() / 2) };
        candidates.truncate(keep);
        println!("exhaustive run: {keep} items remain");
        if keep == WINNERS {
            break;
        }
        bytes = MAX_BYTES.min(2 * bytes);
    }

    for Candidate { polynomials, errors } in &candidates {
        println!("{}:{}", Octal(polynomials), Rates { errors, bytes, levels: &levels });
    }
}

/// Every choice of polynomials that use both the newest and the oldest bit.
/// Reordering the polynomials only reorders the output, so each set appears once.
fn all_codes(rate: usize, order: usize) -> Vec<Candidate> {
    let first = 1 | 1 << (order - 1);
    let last = ((1u32 << order) - 1) as u16;
    let mut polynomials = vec![first; rate];
    let mut codes = vec![];
    loop {
        codes.push(Candidate { polynomials: polynomials.clone(), errors: [0; 4] });
        if codes.len() > MAX_CODES {
            fail("too many codes to search exhaustively; try conv_find_optim_poly_annealing");
        }
        // Advance to the next sequence that does not decrease.
        let Some(index) = polynomials.iter().rposition(|&poly| poly != last) else {
            return codes;
        };
        let next = polynomials[index] + 2;
        polynomials[index..].fill(next);
    }
}

/// Counts the errors of every candidate over `bytes` message bytes.
fn run_round(
    candidates: &mut [Candidate],
    rng: &mut Rng,
    bytes: usize,
    (rate, order): (usize, usize),
    levels: &Levels,
) {
    for candidate in &mut *candidates {
        candidate.errors = [0; 4];
    }
    let mut remaining = bytes;
    while remaining > 0 {
        let len = remaining.min(MAX_BLOCK);
        remaining -= len;
        let channel = Channel::new(rng, len, rate, order, levels);
        let queue = Mutex::new(candidates.chunks_mut(16));
        thread::scope(|scope| {
            for _ in 0..thread::available_parallelism().map_or(1, usize::from) {
                scope.spawn(|| {
                    let mut score = Score::default();
                    loop {
                        // Hold the lock only to take the next chunk.
                        let chunk = queue.lock().expect("workers do not panic").next();
                        let Some(chunk) = chunk else { return };
                        for candidate in chunk {
                            let mut conv = Convolutional::with_traceback(
                                order,
                                &candidate.polynomials,
                                Traceback::Long,
                            )
                            .expect("checked parameters");
                            let errors =
                                channel.score(&mut conv, &mut score).expect("sized buffers");
                            for (total, count) in candidate.errors.iter_mut().zip(errors) {
                                *total += count;
                            }
                        }
                    }
                });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::all_codes;

    #[test]
    fn lists_each_code_once() {
        let codes: Vec<_> = all_codes(2, 4).into_iter().map(|code| code.polynomials).collect();
        let expected = [
            [9, 9],
            [9, 11],
            [9, 13],
            [9, 15],
            [11, 11],
            [11, 13],
            [11, 15],
            [13, 13],
            [13, 15],
            [15, 15],
        ];
        assert_eq!(codes, expected);
    }
}
