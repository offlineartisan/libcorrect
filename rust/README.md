# libcorrect in Rust

A rewrite of libcorrect in Rust with no dependencies. It covers the whole library: convolutional
encoding, hard and soft Viterbi decoding, Reed-Solomon with erasures, the libfec shim, and the
search tools.

| Crate | Contents |
| --- | --- |
| `libcorrect` | The safe Rust API |
| `correct-capi` | `libcorrect.so` and `libcorrect.a`, for `correct.h` and `correct-sse.h` |
| `fec-capi` | `libfec.so` and `libfec.a`, for `fec_shim.h` |
| `correct-tools` | `conv_find_optim_poly`, `conv_find_optim_poly_annealing`, `rs_find_primitive_poly` |
| `difftest` | Fuzzer and benchmark that load the C and Rust libraries side by side |

SIMD kernels are chosen at run time: SSE4.1, AVX2, AVX-512, and GFNI on x86-64, NEON on aarch64.
Other targets use portable code. All of them give the same output.

```sh
cargo build --release    # the shared and static libraries are in target/release
scripts/check.sh         # every check: this is the merge gate
taskset -c 0 target/release/difftest bench target/c-reference/shipped target/release
```

## Compatibility

Output is identical to the C library, bit for bit, wherever the C library has defined behaviour.
That includes two C bugs, because other receivers and stored data depend on the exact bits:

- **The last encoded byte is misaligned.** If the encoded length is not a multiple of 8 bits,
  `bit_writer_flush_byte` shifts the last byte one place too far and loses its first bit. Of the
  codes in `correct.h`, only rate 1/2 with order 6 loses a bit that can be one.
- **The first received symbol is ignored.** After `error_buffer_reset`, the first buffer swap
  returns the zeroed buffer again, so the decoder drops the distances of the first symbol.

Differences from the C library:

| Case | C | Rust |
| --- | --- | --- |
| Reed-Solomon error locator with degree `num_roots` | Reads and can write out of bounds. With one root, any error does this. | Decodes, or reports failure |
| Hard decoding of fewer than `2 * (order - 1)` symbols | Reads past the input | Decodes the symbols given |
| Fewer than `order - 1` symbols, or a block shorter than its parity | Out of bounds | -1 |
| Order below 4 (below 6 with the SSE functions) | Writes out of bounds | Orders 2 to 16 work |
| Polynomial not primitive, or no roots, or more than 254 | Uninitialised tables | Null |
| `root_gap` not coprime to 255, and no unique error position | Uninitialised position | -1 |

Not ported: `conv_find_libfec_poly`, which needs the original libfec. The search tools add two-sided
Gaussian noise. The C channel simulator only ever draws positive noise, so error rates from the two
are not comparable.

## Evidence

This crate is tested, not formally verified. The Rattle proofs in the `rattle-opt` branch cover
separate kernels and say nothing about this code.

- Unmodified C test programs from `tests/` pass when linked against these libraries. Given the same
  random numbers they print the same bit error rates as with the C library. Those programs seed from
  the clock, and `convolutional.c` fails for about 1 seed in 12 with either library, because one of
  its limits is too tight. The check script fixes the seed.
- Fuzzing compares every return value and output byte with the C library, for all 16 field
  polynomials, orders 4 to 16, rates 1/2 to 1/8, clean and adversarial input, repeated use of one
  codec, and the libfec shim. Longest runs on the final kernels: 2,000,000 and 1,500,000 seeds,
  9.9 GB of output, no mismatches.
- The C decoder overrun above makes tiny codes unusable as a reference. A second C build enlarges
  that one allocation by a byte, so that codes with 1 to 4 roots are compared too.
- 1000 digests of C output are checked natively and under emulation on x86-64 CPU models without
  AVX-512, AVX2, and SSE4.1, and on aarch64.

## Speed

Ryzen 9 7900X3D, one pinned core, median of 60 rounds, both libraries called through the C ABI.
C is this repository as shipped (GCC 16.2.1, `-O3`, SSE4.1, the `correct_convolutional_sse_*`
functions). Rust is 1.100.1 with AVX-512 and GFNI selected at run time.

| Workload | C (µs) | Rust (µs) | Speedup |
| --- | ---: | ---: | ---: |
| conv encode r1/2 K=7, 256 B | 11.17 | 0.13 | 89.3× |
| conv encode r1/3 K=9, 256 B | 15.05 | 0.15 | 98.5× |
| Viterbi hard r1/2 K=7, 256 B | 55.79 | 8.46 | 6.6× |
| Viterbi soft r1/2 K=7, 256 B | 52.92 | 9.21 | 5.7× |
| Viterbi soft r1/3 K=7, 256 B | 89.80 | 10.31 | 8.7× |
| Viterbi soft r1/2 K=9, 128 B | 48.78 | 11.42 | 4.3× |
| Viterbi soft r1/3 K=9, 1024 B | 535.28 | 87.75 | 6.1× |
| RS(255,223) encode | 3.87 | 0.08 | 48.4× |
| RS(255,223) decode, no errors | 3.81 | 0.13 | 29.6× |
| RS(255,223) decode, 16 errors | 9.29 | 0.86 | 10.8× |
| RS(255,223) decode, 8 errors + 16 erasures | 9.73 | 1.16 | 8.4× |
| **Geometric mean** | | | **15.2×** |

These numbers do not carry over to other CPUs. No ARM timings exist: NEON has only run under
emulation.
