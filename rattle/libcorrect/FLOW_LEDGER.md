# Rattle DSP Flow Ledger — `libcorrect`

- **Upstream:** `quiet/libcorrect` (commit `ee82e6673a806dfdf0a969b975ab36596ecc5401`), BSD-3-Clause
- **Target hardware:** `x86_64-linux`
- **Locked numerical contract:** **Regime A** (exact bit-for-bit `u8` parity, `0` differing bytes, exact return lengths and `-1` uncorrectable status) across Convolutional (encode, hard Viterbi, linear soft Viterbi) and Reed-Solomon GF(2^8) (encode, decode, decode with erasures, shortened blocks).

## Stage 1 — Oracle Freeze
- **Status:** `done` (lead coordinator)
- **Upstream test baseline:** `reed_solomon_test_runner` (`32/32` passed), `convolutional_test_runner` (`24/24` BER targets passed).
- **Build:** `gcc -O2 -fno-fast-math -Wall -Wextra` linked against Release `libcorrect.a` (`GCC 16.2.1`).
- **Fixtures:** 60 deterministic SHA-256 fixtures under `dsp_flow/libcorrect/oracle/` (`manifest.json`, `sha256sums.txt`), verified 0-byte diff across 2 independent runs.

## Stage 2 — GEDK Pure-Rust Port
- **Status:** `done` (lead coordinator)
- **Workspace:** `dsp_flow/libcorrect/gedk_app/` (`libcorrect_gedk`, standalone `[workspace]`, `default = []` / `rattle = []`, zero extra crates.io deps, `--offline --release`, `0` warnings in `libcorrect_gedk`).
- **Parity:** `6/6` tests passed (`0` differing bytes across all 60 frozen fixtures).
- **Snapshot:** `gedk_app/orig_snapshot/dsp.rs` (`cmp -s` verified).
- **Pinned baseline (`taskset -c 0`, 21 rounds):**
  - `conv_encode_r12_k7_256B = 3.364 us`
  - `conv_decode_hard_r12_k7_256B = 154.574 us`
  - `conv_decode_soft_r12_k7_256B = 154.123 us`
  - `conv_decode_soft_r13_k7_256B = 252.016 us`
  - `conv_decode_soft_r12_k9_128B = 631.091 us`
  - `rs_encode_255_223 = 3.557 us`
  - `rs_decode_255_223_16err = 7.937 us`
  - `rs_decode_255_223_16er_8err = 8.602 us`
  - `rs_decode_255_223_ccsds_16err = 7.532 us`
  - `end_to_end_sum = 1222.795 us`

## Stage 3 — Proved Rattle Baseline
- **Status:** `done`
- **Crate:** `//libcorrect/base:libcorrect_base` (`#![total]`, `proved = True`, `0` axioms / `0` unproved, `rattle_test` `:libcorrect_base_test` passed): 8 proved scalar kernels + **14 mechanized 0-axiom theorems** in `LibCorrectTheorems.antt` (GF(2^8) XOR algebra, Viterbi ACS optimality/monotonicity/renormalization invariants, soft branch-metric bounds).

## Stage 4 — Proved Rattle Optimization
- **Status:** `done`
- **Crates:** `//libcorrect/opt:libcorrect_opt` (`#![total]`, `proved = True`, `0` axioms, `:libcorrect_opt_test` passed) + `//libcorrect:libcorrect_bridge` + `:liblibcorrect_rattle.so` (`o3 = True, whole_program = True`, `-fuse-ld=bfd`).
- **Optimizations:** 16-wide AVX2 `u16x16` Viterbi ACS (`vpminuw` + `vpcmpeqw`), register-resident K=7 & 32-state K=9 fused kernels, AVX2 min-search & renormalization, GF(2^8) `vpshufb` SIMD Reed-Solomon syndromes/Chien search/LFSR encoder.
- **Planted-bug verification:** `2/2` semantic mutations (`viterbi_acs_step_base` tie-break flip & `viterbi_acs_16_opt` survivor inversion) rejected by prover and restored.
- **Assembly audit:** `0` `ud2` across all 19 exported/bridged kernels (`459` `%ymm` in `viterbi_inner_k7_soft_opt`, `243` `%ymm` in `viterbi_inner_k9_soft_r2_opt`).

## Stage 5 — Backport & 3-Way Benchmark
- **Status:** `done`
- **Artifacts:** `dsp_flow/libcorrect/bench/{run.json,timings.csv,run_3way.py}` (15 seeded-shuffled rounds pinned on CPU 0).
- **3-Way Pinned Medians (`orig` → `rattle-opt` → `rust-backport`):**
  - `conv_decode_soft_r12_k9_128B`: `745.77 → 48.30 → 29.44 us` (**`15.44×` / `25.33×`**)
  - `conv_decode_soft_r13_k7_256B`: `424.31 → 28.82 → 21.28 us` (**`14.72×` / `19.94×`**)
  - `conv_decode_soft_r12_k7_256B`: `270.33 → 27.30 → 18.94 us` (**`9.90×` / `14.27×`**)
  - `conv_decode_hard_r12_k7_256B`: `270.25 → 29.00 → 24.04 us` (**`9.32×` / `11.24×`**)
  - `rs_encode_255_223`: `4.74 → 0.81 → 0.77 us` (**`5.87×` / `6.17×`**)
  - `end_to_end_sum`: `1675.10 → 158.73 → 105.94 us` (**`10.55×` / `15.81×`**, `103.5%` capture)

## Stage 6 — Final Check
- **Status:** `done`
- **Gate:** `./dsp_flow/libcorrect/check` exit `0` (`0` axioms, Bazel `2/2` tests, `cargo fmt --check`, default zero-Rattle `6/6` tests, `--features rattle` across `rust`/`base`/`all`/`opt` all `6/6` at `0` differing bytes across 60 fixtures, `orig_snapshot/dsp.rs` intact).
