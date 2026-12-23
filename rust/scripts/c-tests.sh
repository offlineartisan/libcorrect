#!/usr/bin/env bash
# Builds the unmodified C test programs and runs each of them twice with the same random
# numbers: with the Rust libraries, and with the C ones. Both runs must pass and print the
# same error rates.
set -euo pipefail
rust=$(cd "$(dirname "$0")/.." && pwd)
root=$(dirname "$rust")
out=$rust/target/c-tests
mkdir -p "$out"

"$rust/scripts/c-reference.sh"
(cd "$rust" && cargo build --quiet --release -p correct-capi -p fec-capi)
cd "$root"
"${CC:-cc}" -shared -fPIC -o "$out/fixed-seed.so" rust/scripts/fixed-seed.c -ldl

build() { # NAME SOURCES...
    local name=$1
    shift
    "${CC:-cc}" -std=c99 -O2 -w -D_GNU_SOURCE -msse4.1 -I"$root/include" -I"$root/tests/include" \
        -o "$out/$name" "$@" -L"$rust/target/release" -lcorrect -lfec -lm
}

run() { # NAME LIBRARY_DIR LOG
    if ! LD_PRELOAD=$out/fixed-seed.so LD_LIBRARY_PATH=$2 "$out/$1" >"$3" 2>&1; then
        tail -n 5 "$3"
        echo "FAILED: $1 with $2"
        exit 1
    fi
}

build convolutional tests/convolutional.c util/error-sim.c
build convolutional-sse tests/convolutional-sse.c util/error-sim.c util/error-sim-sse.c
build convolutional-shim tests/convolutional-shim.c util/error-sim.c util/error-sim-shim.c
build reed-solomon tests/reed-solomon.c tests/rs_tester.c
build reed-solomon-shim-interop tests/reed-solomon-shim-interop.c tests/rs_tester.c \
    tests/rs_tester_fec_shim.c
for name in convolutional convolutional-sse convolutional-shim reed-solomon \
    reed-solomon-shim-interop; do
    run "$name" "$rust/target/release" "$out/$name-rust.log"
    run "$name" "$rust/target/c-reference/shipped" "$out/$name-c.log"
    cmp "$out/$name-rust.log" "$out/$name-c.log"
    echo "ok: $name ($(grep -c -i pass "$out/$name-rust.log") lines passed, same as C)"
done

# The C library fails this one, because it covers cases that C does not handle.
build abi rust/scripts/abi-test.c
run abi "$rust/target/release" "$out/abi.log"
echo "ok: abi"
