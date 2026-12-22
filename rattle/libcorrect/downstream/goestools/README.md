# Downstream Demo: `libcorrect` → `goestools`

**Headline:** Swapping only `libcorrect.so` underneath unmodified [goestools](https://github.com/pietern/goestools) (`80ece1a7`) `packetdump` accelerates end-to-end GOES-16/17/18 CCSDS LRIT/HRIT satellite frame decoding by **`2.93×` on nominal soft-symbol streams** (`54.18 → 158.70 MSym/s`) and **`2.86×` on RS-error-bearing streams** (`50.57 → 144.72 MSym/s`) using our formally proved 0-axiom Rattle AVX2 kernels (**`3.12×` / `2.91×`** via the zero-Rattle pure-Rust backport) — **beating upstream `goestools`'s hand-written SSE4.1 Viterbi + `-O3` scalar CCSDS Reed-Solomon** with **exact `0` differing bytes** (`1,784,000 / 1,784,000` decoded CADU bytes) and **`32/32` Reed-Solomon + `24/24` Convolutional + `24/24` Convolutional-SSE upstream test cases passing**.

## 1. Injection & Isolation

`goestools` builds `src/decoder/packetdump` against its vendored `vendor/libcorrect` (`a3c8890b`) with `HAVE_SSE=1` enabled by default on x86-64 (`vendor/libcorrect/CMakeLists.txt:73–76`), so `decoder::Viterbi` calls `correct_convolutional_sse_decode_soft` (hand-written SSE4.1, r=1/2, K=7) and `correct_convolutional_sse_encode`, while `decoder::ReedSolomon` calls `correct_reed_solomon_decode` (scalar CCSDS RS(255,223), 4× interleaved per 1020-byte frame).

Zero files in `goestools` or `dsp_flow/libcorrect/upstream/` were modified. All arms execute the **exact same unmodified `packetdump` binary** (`g++ -O3 -DNDEBUG -std=c++14 -DHAVE_SSE=1`), swapping only `libcorrect.so` via `LD_LIBRARY_PATH` (verified via `ldd` and `libcorrect_demo_variant()`):

| Arm | `libcorrect.so` Implementation | Replaced Symbols | Dispatch & Fallback |
|---|---|---|---|
| **Arm A (Stock)** | Unmodified `vendor/libcorrect@a3c8890b` Release (`-O3 -DNDEBUG -msse4.1 -DHAVE_SSE=1`) | None | Hand-written SSE4.1 Viterbi + scalar RS |
| **Arm B1 (Rattle Opt)** | `adapter_rattle_{conv,rs}.c` → proved `liblibcorrect_rattle.so` (`0` axioms, `0` `ud2`) | `correct_convolutional_{sse_,}{encode,decode,decode_soft}`, `correct_reed_solomon_{encode,decode,decode_with_erasures}` | `__builtin_cpu_supports("avx2")` + stock fallback |
| **Arm B2 (Backport)** | `adapter_backport.c` → pure-Rust `libcorrect_gedk` staticlib (zero Rattle dep) | Same | `is_x86_feature_detected!("avx2")` + stock fallback |
| **Arm Profile** | `adapter_profile.c` wrapping stock `libcorrect` (`CLOCK_MONOTONIC_RAW`) | Instrumentation only | Used only in Gate P; never loaded in Gate M |

`ldd` on `packetdump` confirms Arm B1 loads `liblibcorrect_rattle.so` while Arm B2 has zero dependency on any Rattle shared library.

## 2. Correctness & Parity (Regime A)

- **Dependent sanity tool (`compute_sync_words`):** Byte-identical LRIT/HRIT phase 0° and 180° sync words across **Stock**, **Rattle Opt**, and **Backport**.
- **Upstream `libcorrect` test suites (dynamically linked against each arm's `libcorrect.so`):**
  - `reed_solomon_test_runner`: **`32/32` passed** on Stock, Rattle Opt, and Backport.
  - `convolutional_test_runner`: **`24/24` BER cases passed** on Rattle Opt and Backport.
  - `convolutional_sse_test_runner`: **`24/24` BER cases passed** on Rattle Opt and Backport.
- **End-to-end `packetdump` CCSDS CADU parity:** Across both 2,000-frame GOES LRIT streams (`32,768,000` soft symbols → `1,784,000` decoded CADU payload bytes, `sha256: 30012796a702cd42...`):
  - **`diff_bytes_vs_truth = 0`**, **`diff_bytes_across_arms = 0`** on **Stock**, **Rattle Opt**, and **Backport**.

## 3. Benchmark Results (Gates R, P, and M)

**Host:** AMD Ryzen 9 7900X3D (governor: `performance`), Linux `7.3.6-11-omarchy`, `cc (GCC) 16.2.1`.  
**Protocol:** Single unmodified `packetdump` binary across all arms (`LD_LIBRARY_PATH` swapped per invocation), seeded-shuffled interleaved order (`seed=20261221`), pinned to CPU 0 (`taskset -c 0`), 15 rounds, bootstrap 95% CIs (`10,000` resamples). Hardware PMU counters via Linux `perf_event_open` (`inherit=1`).

### Gate R (Direct C ABI Kernel Benchmarks, GOES Frame Sizes, CPU 0)

| Kernel (`libcorrect.so` C ABI) | Stock Median (µs) | Rattle Opt (µs · Speedup) | Backport (µs · Speedup) | Parity |
|---|---:|---:|---:|---|
| `correct_convolutional_sse_decode_soft` (K=7 r=1/2, 16,448b vs **SSE4.1**) | 210.40 | **73.64 · 2.86×** | **51.96 · 4.05×** | 0 diff |
| `correct_convolutional_decode_soft` (K=7 r=1/2, 16,448b vs scalar) | 543.26 | **77.95 · 6.97×** | **51.60 · 10.53×** | 0 diff |
| `correct_convolutional_sse_encode` (K=7 r=1/2, 1,028 B) | 44.30 | **6.32 · 7.01×** | **4.65 · 9.52×** | 0 diff |
| `correct_reed_solomon_decode` (CCSDS 255/223, 0 err) | 4.33 | **2.66 · 1.63×** | **1.04 · 4.16×** | 0 diff |
| `correct_reed_solomon_decode` (CCSDS 255/223, 8 err) | 7.57 | **4.01 · 1.89×** | **1.83 · 4.14×** | 0 diff |
| `correct_reed_solomon_encode` (CCSDS 255/223, 223 B) | 4.43 | **1.28 · 3.45×** | **1.29 · 3.43×** | 0 diff |

### Gate P (Profiled Kernel Share `f` & Amdahl Prediction)

| Workload (2,000 GOES LRIT Frames, 32.77 MSym) | `f` Viterbi | `f` Conv Encode | `f` RS Decode | Total `f` | Amdahl Pred (Rattle / Backport) |
|---|---:|---:|---:|---:|---:|
| `lrit_clean_2000f` (0.8% soft flips, 0 RS byte errors) | 68.3% | 22.5% | 5.4% | **96.2%** | **`2.92×`** / **`4.11×`** |
| `lrit_noisy_2000f` (0.8% soft flips + 24 RS byte errors/frame) | 66.2% | 21.8% | 7.9% | **95.9%** | **`2.89×`** / **`4.05×`** |

### Gate M (End-to-End Unmodified `goestools` `packetdump`, CPU 0, 15 Interleaved Rounds)

| Workload | Stock Median (MSym/s) | Rattle Opt Median (95% CI · MSym/s) | Backport Median (95% CI · MSym/s) | Instructions (Stock → Rattle → Backport) | IPC (Stock → Rattle) |
|---|---:|---:|---:|---:|---:|
| `lrit_clean_2000f` | 604.83 ms (54.18 MSym/s) | **206.47 ms · 2.93×** `[2.82..3.01]` (**158.70 MSym/s**) | **193.96 ms · 3.12×** `[3.00..3.17]` (**168.94 MSym/s**) | 13.51B → **3.65B** (`3.70×` fewer) → **2.83B** (`4.78×` fewer) | 4.61 → 3.65 |
| `lrit_noisy_2000f` | 647.93 ms (50.57 MSym/s) | **226.42 ms · 2.86×** `[2.46..3.17]` (**144.72 MSym/s**) | **222.68 ms · 2.91×** `[2.58..3.23]` (**147.15 MSym/s**) | 13.89B → **3.83B** (`3.63×` fewer) → **2.95B** (`4.71×` fewer) | 4.49 → 3.60 |

**Prediction vs. measurement:**
- **Rattle Opt** tracks Gate P Amdahl predictions within **1.0%** on both workloads (`lrit_clean_2000f`: predicted `2.92×`, measured `2.93×`; `lrit_noisy_2000f`: predicted `2.89×`, measured `2.86×`). Keeping all 64 K=7 Viterbi states register-resident in AVX2 `u16x16` vectors (`vpminuw` + `vpcmpeqw`) plus byte-table convolutional re-encoding and `vpshufb` GF(2⁸) Reed-Solomon cuts retired instructions by **`3.63×–3.70×`** even relative to upstream's hand-written SSE4.1 Viterbi.
- **Backport** measures **`3.12×` / `2.91×`** vs. Gate P predictions of `4.11×` / `4.05×` because Gate P's `~24 ms` non-`libcorrect` floor (process startup, `FileReader`/`FileWriter` I/O, `Derandomizer`, `std::cerr` per-frame RS logging on `lrit_noisy_2000f`) plus `2.1 MB` Rust staticlib dynamic load and `15×order` vs `100×order` traceback window overhead become a larger share once kernel time drops below `150 ms`.

## 4. Caveats & Scope

- **Why `goestools` instead of `libcimbar`:** `libcimbar`'s CMake build requires OpenCV (`find_package(OpenCV REQUIRED)`), which is not installed on this host, and its hot path is dominated by OpenCV image processing rather than Reed-Solomon. `goestools`'s `src/decoder/packetdump` builds offline with zero external dependencies beyond `vendor/libcorrect` and exercises **both** soft-decision Viterbi (`correct_convolutional_sse_decode_soft` + `encode`) and CCSDS Reed-Solomon (`correct_reed_solomon_decode`) on every frame (`f = 95.9–96.2%`).
- **Baseline honesty:** `goestools` is compiled with its default x86-64 `HAVE_SSE=1` Release configuration (`-O3 -msse4.1`), so Gate M compares directly against upstream's **hand-written SSE4.1** Viterbi decoder rather than the scalar fallback (against which our AVX2 Viterbi kernel is `6.97×` Rattle / `10.53×` Backport in Gate R).
- **Synthetic offline streams:** The 2,000-frame GOES LRIT soft-symbol streams are deterministically generated (`seed=20261221`) using the exact CCSDS dual-basis RS(255,223), 4× interleaving, pseudo-randomizer, ASM sync word, and r=1/2 K=7 convolutional encoding inverse of `goestools/src/decoder/packetizer.cc`.

## 5. Reproduce

```bash
./dsp_flow/libcorrect/downstream/goestools/build
./dsp_flow/libcorrect/downstream/goestools/run --rounds 15 --frames 2000
```

Full machine-readable measurements: [`results.json`](results.json).
