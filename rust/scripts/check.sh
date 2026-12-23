#!/usr/bin/env bash
# The local merge gate. Set SEEDS to fuzz for longer.
#
# Needs cmake, a C compiler, and the wasm32-unknown-unknown and
# aarch64-unknown-linux-musl targets. Emulated tests need qemu-user-static.
set -euo pipefail
cd "$(dirname "$0")/.."
seeds=${SEEDS:-200000}
step() { printf '\n== %s\n' "$*"; }

step "format and lint"
cargo fmt --check
cargo clippy --quiet --all-targets -- -D warnings
cargo clippy --quiet --target wasm32-unknown-unknown -p libcorrect -- -D warnings

step "unit tests, with overflow checks"
cargo test --quiet

step "C test programs against the Rust libraries"
scripts/c-tests.sh

step "differential fuzzing against the C library, $seeds seeds each"
cargo build --quiet --release
difftest=target/release/difftest
diff <($difftest golden target/c-reference/overread 1000 1) crates/difftest/tests/golden.txt
$difftest check target/c-reference/shipped target/release 0 "$seeds" 5
$difftest check target/c-reference/overread target/release 0 "$seeds" 1

step "x86 CPUs with fewer instruction sets, emulated"
tests=$(cargo test --release --no-run -p libcorrect -p difftest --message-format=json 2>/dev/null |
    grep -o '"executable":"[^"]*"' | cut -d'"' -f4 | grep -v '/difftest$')
for cpu in Haswell Nehalem Conroe; do
    for test in $tests; do
        qemu-x86_64-static -cpu "$cpu" "$test" --quiet >target/emulated.log 2>&1 ||
            { cat target/emulated.log; exit 1; }
    done
    echo "ok: $cpu"
done

step "aarch64 with NEON, emulated"
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld \
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER=qemu-aarch64-static \
    cargo test --quiet --release --target aarch64-unknown-linux-musl -p libcorrect -p difftest

printf '\nall checks passed\n'
