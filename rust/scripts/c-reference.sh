#!/usr/bin/env bash
# Builds the C library in this repository for comparison with the Rust one:
#
#   target/c-reference/shipped    the sources as they are, with the shipped flags
#   target/c-reference/overread   the same with one allocation enlarged by a byte
#
# The C Reed-Solomon decoder reads one byte past `element_exp[i]`, and may then write past
# `error_roots`, if the error locator has as many coefficients as there are parity bytes.
# That makes the result depend on heap contents. The second build defines that case, so
# that codes with very few parity bytes can be compared too.
set -euo pipefail
rust=$(cd "$(dirname "$0")/.." && pwd)
root=$(dirname "$rust")
out=$rust/target/c-reference

build() { # NAME SOURCE_DIR
    cmake -S "$2" -B "$out/$1-build" -DCMAKE_BUILD_TYPE=Release >"$out/$1.log" 2>&1
    cmake --build "$out/$1-build" --parallel --target correct fec_shim_shared >>"$out/$1.log" 2>&1
    mkdir -p "$out/$1"
    cp "$out/$1-build"/lib/lib{correct,fec}.so "$out/$1/"
}

mkdir -p "$out/overread-source"
cp -r "$root"/{CMakeLists.txt,include,src,tests,tools,util} "$out/overread-source/"
decode=$out/overread-source/src/reed-solomon/decode.c
sed -i \
    -e 's/rs->element_exp\[i\] = malloc(rs->min_distance \*/rs->element_exp[i] = malloc((rs->min_distance + 1) */' \
    -e 's/polynomial_build_exp_lut(rs->field, i, rs->min_distance - 1, rs->element_exp/polynomial_build_exp_lut(rs->field, i, rs->min_distance, rs->element_exp/' \
    "$decode"
[[ $(diff "$root/src/reed-solomon/decode.c" "$decode" | grep -c '^>') == 2 ]]

build shipped "$root"
build overread "$out/overread-source"
