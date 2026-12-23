//! Search for a good convolutional code by simulated annealing, for shapes with too
//! many codes to try them all.
//!
//! The best code so far is printed whenever it changes, so the search can be
//! interrupted at any time.

use correct_tools::{Channel, Levels, MAX_BLOCK, Octal, Rates, Rng, Score, arguments, cost, fail};
use libcorrect::Convolutional;
use libcorrect::convolutional::Traceback;
use std::thread;

const USAGE: &str = "conv_find_optim_poly_annealing RATE ORDER BYTES ROUNDS

RATE is the number of transmitted bits per message bit, ORDER the constraint length,
BYTES the message length for scoring each code, and ROUNDS the number of restarts from
the best code.";

struct Search {
    rate: usize,
    order: usize,
    bytes: usize,
    levels: Levels,
    rng: Rng,
}

/// How a round of annealing cools down.
struct Schedule {
    steps: usize,
    temperature: f64,
    cooling: f64,
}

fn main() {
    let [rate, order, bytes, rounds] = arguments(USAGE);
    if !(2..=8).contains(&rate) || !(3..=16).contains(&order) {
        fail("RATE must be from 2 to 8, and ORDER from 3 to 16");
    }
    let levels = match order {
        ..=6 => [6.0, 5.5, 5.0, 4.5],
        7 | 8 => [5.5, 5.0, 4.5, 4.0],
        9 | 10 => [5.0, 4.5, 4.0, 3.5],
        11..=13 => [4.5, 4.0, 3.5, 3.0],
        _ => [3.5, 3.0, 2.5, 2.0],
    };
    let mut search = Search { rate, order, bytes, levels, rng: Rng::from_time() };

    let ends = 1 | 1 << (order - 1);
    let mut best: Vec<u16> =
        (0..rate).map(|_| ends | (search.rng.below(1 << (order - 2)) as u16) << 1).collect();
    for round in 0..rounds {
        // Later rounds start hot, to leave the neighbourhood of the best code.
        let schedule = if round == 0 {
            Schedule { steps: 500, temperature: 0.5, cooling: 0.985 }
        } else {
            Schedule { steps: 100, temperature: 250.0, cooling: 0.95 }
        };
        best = search.anneal(best, schedule);
    }
    println!("best state:{}", Octal(&best));
}

impl Search {
    fn anneal(&mut self, start: Vec<u16>, schedule: Schedule) -> Vec<u16> {
        let mut state_cost = self.cost(&start);
        let (mut best, mut best_cost) = (start.clone(), state_cost);
        let mut state = start;
        let mut temperature = schedule.temperature;
        for _ in 0..schedule.steps {
            let neighbor = self.neighbor(&state);
            let neighbor_cost = self.cost(&neighbor);
            if self.accept(state_cost, neighbor_cost, temperature) {
                (state, state_cost) = (neighbor, neighbor_cost);
            }
            if state_cost < best_cost {
                best_cost = state_cost;
                best.clone_from(&state);
                println!("best so far:{}", Octal(&best));
            }
            temperature *= schedule.cooling;
        }
        best
    }

    /// Always moves to a better code, and sometimes to a worse one.
    fn accept(&mut self, from: f64, to: f64, temperature: f64) -> bool {
        to < from || ((from - to) / (from * temperature)).exp() > self.rng.unit()
    }

    /// Flips a few random taps, but never the newest or oldest bit, which would give
    /// a shorter code.
    fn neighbor(&mut self, code: &[u16]) -> Vec<u16> {
        let inner = self.order - 2;
        let mut taps: Vec<usize> = (0..self.rate * inner).collect();
        let mut flips = 1;
        while flips < taps.len() && self.rng.unit() > 0.4 {
            flips += 1;
        }
        let mut neighbor = code.to_vec();
        for i in 0..flips {
            let j = i + self.rng.below(taps.len() - i);
            taps.swap(i, j);
            neighbor[taps[i] / inner] ^= 2 << (taps[i] % inner);
        }
        neighbor
    }

    /// Scores a code on fresh messages, sharing the work between threads.
    fn cost(&mut self, code: &[u16]) -> f64 {
        let threads = thread::available_parallelism().map_or(1, usize::from);
        let blocks: Vec<usize> = (0..self.bytes.div_ceil(MAX_BLOCK))
            .map(|i| MAX_BLOCK.min(self.bytes - i * MAX_BLOCK))
            .collect();
        let mut errors = [0; 4];
        thread::scope(|scope| {
            let workers: Vec<_> = blocks
                .chunks(blocks.len().div_ceil(threads))
                .map(|blocks| {
                    let mut rng = Rng::new(self.rng.next_u64());
                    let (rate, order, levels) = (self.rate, self.order, &self.levels);
                    scope.spawn(move || {
                        let mut conv = Convolutional::with_traceback(order, code, Traceback::Long)
                            .expect("checked parameters");
                        let mut score = Score::default();
                        let mut errors = [0; 4];
                        for &len in blocks {
                            let channel = Channel::new(&mut rng, len, rate, order, levels);
                            let counts =
                                channel.score(&mut conv, &mut score).expect("sized buffers");
                            for (total, count) in errors.iter_mut().zip(counts) {
                                *total += count;
                            }
                        }
                        errors
                    })
                })
                .collect();
            for worker in workers {
                let counts = worker.join().expect("workers do not panic");
                for (total, count) in errors.iter_mut().zip(counts) {
                    *total += count;
                }
            }
        });
        let rates = Rates { errors: &errors, bytes: self.bytes, levels: &self.levels };
        println!("poly:{} error:{rates}", Octal(code));
        cost(&errors)
    }
}
