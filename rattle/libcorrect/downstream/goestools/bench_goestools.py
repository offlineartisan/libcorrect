#!/usr/bin/env python3
"""
goestools Downstream Benchmark Harness (Gates R, P, and M).

Runs the unmodified `goestools` `packetdump` binary (CCSDS GOES-16/17/18
LRIT/HRIT Viterbi + Reed-Solomon packet decoder), swapping ONLY `libcorrect.so`
via `LD_LIBRARY_PATH`:
  - stock:    unmodified vendor/libcorrect Release build (-O3 -DNDEBUG -msse4.1, HAVE_SSE=1)
  - rattle:   proved 0-axiom Rattle AVX2 kernels (liblibcorrect_rattle.so)
  - backport: pure-Rust Bucket-A backport staticlib (libcorrect_gedk, zero Rattle dep)
  - profile:  stock + nanosecond kernel profiler for Gate P Amdahl fraction f

Protocol:
  - Seeded-shuffled interleaved execution (`seed=20261221`) pinned to CPU 0 (`taskset -c 0`)
  - 15 rounds (configurable via `--rounds`), bootstrap 95% CIs (10,000 resamples)
  - Hardware PMU counters (`cycles`, `instructions`, IPC) via Linux `perf_event_open`
  - Exact Regime A bit-for-bit parity check (0 differing bytes) across all arms
"""

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import platform
import random
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Linux user-space perf_event_open hardware PMU counters (cycles + instructions)
# ---------------------------------------------------------------------------
class PerfCounters:
    SYS_PERF_EVENT_OPEN = 298
    PERF_TYPE_HARDWARE = 0
    PERF_COUNT_HW_CPU_CYCLES = 0
    PERF_COUNT_HW_INSTRUCTIONS = 1
    PERF_EVENT_IOC_RESET = 0x2403
    PERF_EVENT_IOC_ENABLE = 0x2400
    PERF_EVENT_IOC_DISABLE = 0x2401

    def __init__(self, inherit: bool = False):
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.fds = {}
        # disabled=1 (bit 0), inherit (bit 1), exclude_kernel=1 (bit 5), exclude_hv=1 (bit 6)
        flags = (1 << 0) | (1 << 5) | (1 << 6)
        if inherit:
            flags |= (1 << 1)
        for name, cfg in [
            ("cycles", self.PERF_COUNT_HW_CPU_CYCLES),
            ("instructions", self.PERF_COUNT_HW_INSTRUCTIONS),
        ]:
            attr = struct.pack("IIQQQQQ", self.PERF_TYPE_HARDWARE, 128, cfg, 0, 0, 0, flags)
            attr += b"\x00" * (128 - len(attr))
            fd = self.libc.syscall(self.SYS_PERF_EVENT_OPEN, attr, 0, -1, -1, 0)
            if fd >= 0:
                self.fds[name] = fd

    def start(self):
        for fd in self.fds.values():
            fcntl.ioctl(fd, self.PERF_EVENT_IOC_RESET, 0)
            fcntl.ioctl(fd, self.PERF_EVENT_IOC_ENABLE, 0)

    def stop(self):
        out = {}
        for name, fd in self.fds.items():
            fcntl.ioctl(fd, self.PERF_EVENT_IOC_DISABLE, 0)
            out[name] = struct.unpack("Q", os.read(fd, 8))[0]
        return out

    def close(self):
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------
def bootstrap_ratio_ci(base_vals, opt_vals, n_boot=10000, seed=20261221):
    rng = random.Random(seed)
    n_b = len(base_vals)
    n_o = len(opt_vals)
    ratios = []
    for _ in range(n_boot):
        mb = statistics.median(base_vals[rng.randrange(n_b)] for _ in range(n_b))
        mo = statistics.median(opt_vals[rng.randrange(n_o)] for _ in range(n_o))
        ratios.append(mb / mo)
    ratios.sort()
    lo = ratios[int(0.025 * n_boot)]
    hi = ratios[int(0.975 * n_boot)]
    med = statistics.median(base_vals) / statistics.median(opt_vals)
    return {"median": med, "ci95_lo": lo, "ci95_hi": hi}


def read_cpu_info():
    model = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    gov = "unknown"
    try:
        gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
    except OSError:
        pass
    cc_ver = subprocess.check_output(["cc", "--version"], text=True).splitlines()[0]
    return {
        "cpu_model": model,
        "governor": gov,
        "kernel": platform.release(),
        "compiler": cc_ver,
    }


# ---------------------------------------------------------------------------
# Synthetic GOES-16/17/18 LRIT CCSDS soft-symbol stream generator
# Exact inverse of goestools/src/decoder/packetizer.cc
# ---------------------------------------------------------------------------
def build_ccsds_tables():
    # Dual-basis conversion matrix from goestools/src/decoder/reed_solomon.cc (CCSDS 101.0-B-6-S Annex A)
    tal = [
        0b11111110,
        0b01101001,
        0b01101011,
        0b00001101,
        0b11101111,
        0b11110010,
        0b01011011,
        0b11000111,
    ]
    conv_to_dual = bytearray(256)
    dual_to_conv = bytearray(256)
    for i in range(256):
        d = 0
        for j in range(8):
            v = bin(i & tal[j]).count("1") & 1
            d |= v << (7 - j)
        conv_to_dual[i] = d
        dual_to_conv[d] = i

    # CCSDS pseudo-randomizer table from goestools/src/decoder/derandomizer.cc
    derand = bytearray(1020)
    lfsr = 0xFF
    for i in range(1020):
        b = 0
        for _ in range(8):
            b = ((b << 1) | (lfsr & 1)) & 0xFF
            bit = ((lfsr >> 7) ^ (lfsr >> 5) ^ (lfsr >> 3) ^ (lfsr >> 0)) & 1
            lfsr = ((lfsr >> 1) | (bit << 7)) & 0xFF
        derand[i] = b
    return bytes(conv_to_dual), bytes(dual_to_conv), bytes(derand)


def load_libcorrect_ctypes(lib_path: Path):
    lib = ctypes.CDLL(str(lib_path))
    lib.libcorrect_demo_variant.restype = ctypes.c_char_p

    lib.correct_convolutional_create.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint16)]
    lib.correct_convolutional_create.restype = ctypes.c_void_p
    lib.correct_convolutional_destroy.argtypes = [ctypes.c_void_p]
    lib.correct_convolutional_encode_len.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.correct_convolutional_encode_len.restype = ctypes.c_size_t
    lib.correct_convolutional_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    lib.correct_convolutional_encode.restype = ctypes.c_size_t
    lib.correct_convolutional_decode_soft.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    lib.correct_convolutional_decode_soft.restype = ctypes.c_ssize_t

    lib.correct_convolutional_sse_create.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint16)]
    lib.correct_convolutional_sse_create.restype = ctypes.c_void_p
    lib.correct_convolutional_sse_destroy.argtypes = [ctypes.c_void_p]
    lib.correct_convolutional_sse_encode_len.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.correct_convolutional_sse_encode_len.restype = ctypes.c_size_t
    lib.correct_convolutional_sse_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    lib.correct_convolutional_sse_encode.restype = ctypes.c_size_t
    lib.correct_convolutional_sse_decode_soft.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    lib.correct_convolutional_sse_decode_soft.restype = ctypes.c_ssize_t

    lib.correct_reed_solomon_create.argtypes = [ctypes.c_uint16, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_size_t]
    lib.correct_reed_solomon_create.restype = ctypes.c_void_p
    lib.correct_reed_solomon_destroy.argtypes = [ctypes.c_void_p]
    lib.correct_reed_solomon_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    lib.correct_reed_solomon_encode.restype = ctypes.c_ssize_t
    lib.correct_reed_solomon_decode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    lib.correct_reed_solomon_decode.restype = ctypes.c_ssize_t
    return lib


def generate_goes_streams(work_dir: Path, n_frames: int = 2000):
    """Generate deterministic GOES LRIT soft-symbol streams (clean & RS-error-bearing)."""
    data_dir = work_dir / "streams"
    data_dir.mkdir(parents=True, exist_ok=True)
    clean_path = data_dir / f"goes_lrit_clean_{n_frames}f.soft"
    noisy_path = data_dir / f"goes_lrit_noisy_{n_frames}f.soft"
    truth_path = data_dir / f"goes_lrit_truth_{n_frames}f.bin"
    if clean_path.exists() and noisy_path.exists() and truth_path.exists():
        return clean_path, noisy_path, truth_path

    lib = load_libcorrect_ctypes(work_dir / "install-stock/lib/libcorrect.so")
    conv_to_dual, dual_to_conv, derand = build_ccsds_tables()
    rs = lib.correct_reed_solomon_create(0x187, 112, 11, 32)
    poly = (ctypes.c_uint16 * 2)(0x4F, 0x6D)
    conv = lib.correct_convolutional_create(2, 7, poly)

    rng = random.Random(20261221)
    asm = bytes([0x1A, 0xCF, 0xFC, 0x1D])

    truth_buf = bytearray()
    clean_frames = bytearray(b"\x00\x00\x00\x00")  # 4-byte prelude
    noisy_frames = bytearray(b"\x00\x00\x00\x00")  # 4-byte prelude

    blk_in = ctypes.create_string_buffer(223)
    blk_out = ctypes.create_string_buffer(255)

    for f in range(n_frames):
        payload = bytes(rng.getrandbits(8) for _ in range(892))
        truth_buf.extend(payload)

        interleaved_clean = bytearray(1020)
        interleaved_noisy = bytearray(1020)
        for i in range(4):
            for j in range(223):
                blk_in[j] = dual_to_conv[payload[j * 4 + i]]
            rv = lib.correct_reed_solomon_encode(rs, blk_in, 223, blk_out)
            assert rv == 255
            enc_bytes = bytearray(blk_out.raw)
            for j in range(255):
                interleaved_clean[j * 4 + i] = conv_to_dual[enc_bytes[j]]
            # Inject 6 deterministic byte errors per RS block (24 byte errors/frame, well within t=16)
            for e in range(6):
                pos = (f * 37 + i * 53 + e * 41) % 255
                enc_bytes[pos] ^= (0x3A ^ ((f + e + 1) & 0xFF)) or 1
            for j in range(255):
                interleaved_noisy[j * 4 + i] = conv_to_dual[enc_bytes[j]]

        for j in range(1020):
            interleaved_clean[j] ^= derand[j]
            interleaved_noisy[j] ^= derand[j]

        clean_frames.extend(asm)
        clean_frames.extend(interleaved_clean)
        noisy_frames.extend(asm)
        noisy_frames.extend(interleaved_noisy)

    # Trailing ASM + 4 bytes so final frame has full lookahead for packetizer
    clean_frames.extend(asm + b"\x00" * 4)
    noisy_frames.extend(asm + b"\x00" * 4)

    def to_soft_stream(raw_bytes: bytes, flip_rate: float) -> bytes:
        enc_bits = lib.correct_convolutional_encode_len(conv, len(raw_bytes))
        enc_bytes_len = (enc_bits + 7) // 8
        enc_out = ctypes.create_string_buffer(enc_bytes_len)
        written = lib.correct_convolutional_encode(conv, raw_bytes, len(raw_bytes), enc_out)
        assert written == enc_bits
        # Unpack bits to soft symbols: 0 -> 16, 1 -> 239 (realistic soft LLR magnitudes)
        raw = enc_out.raw
        # Fast lookup table: 1 byte -> 8 soft symbols
        lut = []
        for b in range(256):
            s = bytearray(8)
            for k in range(8):
                s[k] = 239 if ((b >> (7 - k)) & 1) else 16
            lut.append(bytes(s))
        soft = bytearray(b"".join(lut[b] for b in raw))
        # Trim to exact needed symbols: prelude(64) + n_frames*16384 + trailing_sync(64)
        total_syms = 64 + n_frames * 16384 + 64
        soft = soft[:total_syms]
        # Inject deterministic sparse soft-channel noise (away from sync words so lock stays clean)
        if flip_rate > 0:
            step = int(1.0 / flip_rate)
            for idx in range(64 + 64, total_syms - 64, step):
                # Skip sync word regions (every 16384 symbols, first 64 symbols)
                if (idx - 64) % 16384 < 64:
                    continue
                soft[idx] = 255 - soft[idx]
        return bytes(soft)

    clean_soft = to_soft_stream(bytes(clean_frames), flip_rate=0.008)
    noisy_soft = to_soft_stream(bytes(noisy_frames), flip_rate=0.008)

    lib.correct_reed_solomon_destroy(rs)
    lib.correct_convolutional_destroy(conv)

    truth_path.write_bytes(bytes(truth_buf))
    clean_path.write_bytes(clean_soft)
    noisy_path.write_bytes(noisy_soft)
    return clean_path, noisy_path, truth_path


# ---------------------------------------------------------------------------
# Gate R: Direct C ABI kernel benchmarks (stock vs rattle vs backport)
# ---------------------------------------------------------------------------
def run_gate_r_worker(arm: str, lib_path: Path, iters_viterbi: int, iters_rs: int, rounds: int):
    lib = load_libcorrect_ctypes(lib_path)
    variant = lib.libcorrect_demo_variant().decode("ascii")
    assert variant == arm, f"Expected variant {arm}, got {variant}"

    rng = random.Random(20261221)
    poly = (ctypes.c_uint16 * 2)(0x4F, 0x6D)
    conv_scalar = lib.correct_convolutional_create(2, 7, poly)
    conv_sse = lib.correct_convolutional_sse_create(2, 7, poly)
    rs = lib.correct_reed_solomon_create(0x187, 112, 11, 32)

    # Exact GOES frame sizes: 1028 bytes -> 16448 soft bits (r=1/2 K=7), 223B -> 255B CCSDS RS
    msg_conv = bytes(rng.getrandbits(8) for _ in range(1028))
    enc_bits = lib.correct_convolutional_encode_len(conv_scalar, len(msg_conv))
    enc_conv = ctypes.create_string_buffer((enc_bits + 7) // 8)
    lib.correct_convolutional_encode(conv_scalar, msg_conv, len(msg_conv), enc_conv)
    n_soft_bits = 16448
    soft_in = bytearray(n_soft_bits)
    for i in range(n_soft_bits):
        bit = (enc_conv.raw[i >> 3] >> (7 - (i & 7))) & 1
        soft_in[i] = 239 if bit else 16
    for i in range(50, n_soft_bits - 64, 130):
        soft_in[i] = 255 - soft_in[i]
    soft_buf = ctypes.create_string_buffer(bytes(soft_in), n_soft_bits)
    dec_conv = ctypes.create_string_buffer(2048)

    msg_rs = bytes(rng.getrandbits(8) for _ in range(223))
    rs_clean = ctypes.create_string_buffer(255)
    lib.correct_reed_solomon_encode(rs, msg_rs, 223, rs_clean)
    rs_err_bytes = bytearray(rs_clean.raw)
    for e in range(8):
        rs_err_bytes[e * 29 + 3] ^= 0x5A + e
    rs_err = ctypes.create_string_buffer(bytes(rs_err_bytes), 255)
    rs_out = ctypes.create_string_buffer(223)

    # Warmup
    lib.correct_convolutional_sse_decode_soft(conv_sse, soft_buf, n_soft_bits, dec_conv)
    lib.correct_convolutional_decode_soft(conv_scalar, soft_buf, n_soft_bits, dec_conv)
    lib.correct_convolutional_sse_encode(conv_sse, msg_conv, 1028, enc_conv)
    lib.correct_reed_solomon_decode(rs, rs_clean, 255, rs_out)
    lib.correct_reed_solomon_decode(rs, rs_err, 255, rs_out)
    lib.correct_reed_solomon_encode(rs, msg_rs, 223, rs_clean)

    # Verify exact parity outputs (hashes)
    hashes = {}
    lib.correct_convolutional_sse_decode_soft(conv_sse, soft_buf, n_soft_bits, dec_conv)
    hashes["viterbi_sse_soft_k7_16448b"] = hashlib.sha256(dec_conv.raw[:1027]).hexdigest()
    lib.correct_convolutional_decode_soft(conv_scalar, soft_buf, n_soft_bits, dec_conv)
    hashes["viterbi_scalar_soft_k7_16448b"] = hashlib.sha256(dec_conv.raw[:1027]).hexdigest()
    lib.correct_convolutional_sse_encode(conv_sse, msg_conv, 1028, enc_conv)
    hashes["conv_encode_k7_1028B"] = hashlib.sha256(enc_conv.raw).hexdigest()
    lib.correct_reed_solomon_decode(rs, rs_clean, 255, rs_out)
    hashes["rs_decode_ccsds_0err"] = hashlib.sha256(rs_out.raw[:223]).hexdigest()
    lib.correct_reed_solomon_decode(rs, rs_err, 255, rs_out)
    hashes["rs_decode_ccsds_8err"] = hashlib.sha256(rs_out.raw[:223]).hexdigest()
    lib.correct_reed_solomon_encode(rs, msg_rs, 223, rs_clean)
    hashes["rs_encode_ccsds_223B"] = hashlib.sha256(rs_clean.raw[:255]).hexdigest()

    kernels = [
        ("viterbi_sse_soft_k7_16448b", iters_viterbi,
         lambda: lib.correct_convolutional_sse_decode_soft(conv_sse, soft_buf, n_soft_bits, dec_conv)),
        ("viterbi_scalar_soft_k7_16448b", iters_viterbi,
         lambda: lib.correct_convolutional_decode_soft(conv_scalar, soft_buf, n_soft_bits, dec_conv)),
        ("conv_encode_k7_1028B", iters_rs,
         lambda: lib.correct_convolutional_sse_encode(conv_sse, msg_conv, 1028, enc_conv)),
        ("rs_decode_ccsds_0err", iters_rs,
         lambda: lib.correct_reed_solomon_decode(rs, rs_clean, 255, rs_out)),
        ("rs_decode_ccsds_8err", iters_rs,
         lambda: lib.correct_reed_solomon_decode(rs, rs_err, 255, rs_out)),
        ("rs_encode_ccsds_223B", iters_rs,
         lambda: lib.correct_reed_solomon_encode(rs, msg_rs, 223, rs_clean)),
    ]

    timings = {k: [] for k, _, _ in kernels}
    for _ in range(rounds):
        for name, iters, fn in kernels:
            t0 = time.perf_counter_ns()
            for _ in range(iters):
                fn()
            dt = time.perf_counter_ns() - t0
            timings[name].append(dt / iters / 1e3)  # microseconds per call

    lib.correct_reed_solomon_destroy(rs)
    lib.correct_convolutional_sse_destroy(conv_sse)
    lib.correct_convolutional_destroy(conv_scalar)
    return {"arm": arm, "variant": variant, "timings_us": timings, "hashes": hashes}


def run_gate_r(work_dir: Path, rounds: int):
    results = {}
    for arm in ["stock", "rattle", "backport"]:
        cmd = [
            "taskset", "-c", "0", sys.executable, __file__,
            "--gate-r-worker", arm,
            "--work-dir", str(work_dir),
            "--rounds", str(rounds),
        ]
        out = subprocess.check_output(cmd, text=True)
        results[arm] = json.loads(out)

    # Verify exact Regime A parity across all 3 arms on every Gate R kernel
    for k in results["stock"]["hashes"]:
        h_s = results["stock"]["hashes"][k]
        h_r = results["rattle"]["hashes"][k]
        h_b = results["backport"]["hashes"][k]
        if not (h_s == h_r == h_b):
            raise RuntimeError(f"Gate R parity mismatch on {k}: stock={h_s} rattle={h_r} backport={h_b}")

    summary = {}
    for k in results["stock"]["timings_us"]:
        s_vals = results["stock"]["timings_us"][k]
        r_vals = results["rattle"]["timings_us"][k]
        b_vals = results["backport"]["timings_us"][k]
        summary[k] = {
            "stock_us": statistics.median(s_vals),
            "rattle_us": statistics.median(r_vals),
            "backport_us": statistics.median(b_vals),
            "rattle_speedup": bootstrap_ratio_ci(s_vals, r_vals),
            "backport_speedup": bootstrap_ratio_ci(s_vals, b_vals),
            "sha256": results["stock"]["hashes"][k],
        }
    return summary


# ---------------------------------------------------------------------------
# Gate P: Profile unmodified packetdump with install-profile/lib/libcorrect.so
# ---------------------------------------------------------------------------
def run_gate_p(work_dir: Path, streams: dict, gate_r: dict):
    packetdump = work_dir / "bin/packetdump"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(work_dir / "install-profile/lib")
    gate_p = {}
    for wid, spath in streams.items():
        with tempfile.TemporaryDirectory() as td:
            prof_json = Path(td) / "prof.json"
            out_bin = Path(td) / "packets.bin"
            env["LIBCORRECT_PROFILE_OUT"] = str(prof_json)
            with open(spath, "rb") as fin:
                t0 = time.perf_counter_ns()
                subprocess.run(
                    ["taskset", "-c", "0", str(packetdump)],
                    stdin=fin, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    cwd=td, env=env, check=True,
                )
                wall_ns = time.perf_counter_ns() - t0
            prof = json.loads(prof_json.read_text())
            f_viterbi = prof["conv_decode_soft_ns"] / wall_ns
            f_conv_enc = prof["conv_encode_ns"] / wall_ns
            f_rs = prof["rs_decode_ns"] / wall_ns
            f_total = min(1.0, f_viterbi + f_conv_enc + f_rs)

            # Component-weighted Amdahl prediction using Gate R speedups vs stock SSE4.1 + scalar RS
            rs_key = "rs_decode_ccsds_0err" if "clean" in wid else "rs_decode_ccsds_8err"
            pred = {}
            for arm_key in ["rattle_speedup", "backport_speedup"]:
                s_vit = gate_r["viterbi_sse_soft_k7_16448b"][arm_key]["median"]
                s_enc = gate_r["conv_encode_k7_1028B"][arm_key]["median"]
                s_rs = gate_r[rs_key][arm_key]["median"]
                denom = max(0.0, 1.0 - f_total) + f_viterbi / s_vit + f_conv_enc / s_enc + f_rs / s_rs
                pred[arm_key.replace("_speedup", "")] = 1.0 / denom

            gate_p[wid] = {
                "wall_ms": wall_ns / 1e6,
                "f_viterbi": f_viterbi,
                "f_conv_encode": f_conv_enc,
                "f_rs_decode": f_rs,
                "f_total": f_total,
                "calls": {
                    "conv_decode_soft": prof["conv_decode_soft_calls"],
                    "conv_encode": prof["conv_encode_calls"],
                    "rs_decode": prof["rs_decode_calls"],
                },
                "amdahl_pred": pred,
            }
    return gate_p


# ---------------------------------------------------------------------------
# Gate M: Interleaved A/B/C in unmodified goestools packetdump + PMU counters
# ---------------------------------------------------------------------------
def run_packetdump_once(work_dir: Path, arm: str, stream_path: Path, run_dir: Path):
    packetdump = work_dir / "bin/packetdump"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(work_dir / f"install-{arm}/lib")
    for p in run_dir.glob("packets-*.raw"):
        p.unlink()

    perf = PerfCounters(inherit=True)
    with open(stream_path, "rb") as fin:
        perf.start()
        t0 = time.perf_counter_ns()
        subprocess.run(
            ["taskset", "-c", "0", str(packetdump)],
            stdin=fin, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            cwd=str(run_dir), env=env, check=True,
        )
        wall_ns = time.perf_counter_ns() - t0
        pmu = perf.stop()
    perf.close()
    return wall_ns / 1e6, pmu


def run_gate_m(work_dir: Path, streams: dict, truth_path: Path, n_frames: int, rounds: int, seed: int):
    truth_bytes = truth_path.read_bytes()
    truth_sha = hashlib.sha256(truth_bytes).hexdigest()
    arms = ["stock", "rattle", "backport"]
    rng = random.Random(seed)
    gate_m = {}

    for wid, spath in streams.items():
        # Warmup + exact parity check across all 3 arms
        arm_hashes = {}
        for arm in arms:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                run_packetdump_once(work_dir, arm, spath, td_p)
                raw_files = sorted(td_p.glob("packets-*.raw"))
                if not raw_files:
                    raise RuntimeError(f"Gate M produced no packets-*.raw for {wid}/{arm}")
                got = b"".join(p.read_bytes() for p in raw_files)
                if len(got) != len(truth_bytes):
                    raise RuntimeError(
                        f"Gate M output length mismatch for {wid}/{arm}: got {len(got)} vs truth {len(truth_bytes)}"
                    )
                diff_bytes = sum(1 for a, b in zip(got, truth_bytes) if a != b)
                if diff_bytes != 0:
                    raise RuntimeError(f"Gate M parity failure on {wid}/{arm}: {diff_bytes} differing bytes!")
                arm_hashes[arm] = hashlib.sha256(got).hexdigest()
                assert arm_hashes[arm] == truth_sha

        # Timed interleaved rounds (seeded-shuffled order per round)
        times_ms = {a: [] for a in arms}
        cycles = {a: [] for a in arms}
        insns = {a: [] for a in arms}
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for r in range(rounds):
                order = list(arms)
                rng.shuffle(order)
                for arm in order:
                    ms, pmu = run_packetdump_once(work_dir, arm, spath, td_p)
                    times_ms[arm].append(ms)
                    if "cycles" in pmu:
                        cycles[arm].append(pmu["cycles"])
                    if "instructions" in pmu:
                        insns[arm].append(pmu["instructions"])

        total_syms = n_frames * 16384
        entry = {
            "n_frames": n_frames,
            "total_symbols": total_syms,
            "decoded_bytes": len(truth_bytes),
            "truth_sha256": truth_sha,
            "diff_bytes_vs_truth": 0,
            "diff_bytes_across_arms": 0,
            "rounds": rounds,
            "arms": {},
        }
        for arm in arms:
            med_ms = statistics.median(times_ms[arm])
            med_cyc = statistics.median(cycles[arm]) if cycles[arm] else None
            med_ins = statistics.median(insns[arm]) if insns[arm] else None
            ipc = (med_ins / med_cyc) if (med_cyc and med_ins) else None
            entry["arms"][arm] = {
                "median_ms": med_ms,
                "frames_per_sec": n_frames / (med_ms / 1e3),
                "msym_per_sec": (total_syms / 1e6) / (med_ms / 1e3),
                "cycles_median": med_cyc,
                "instructions_median": med_ins,
                "ipc": ipc,
                "samples_ms": times_ms[arm],
            }
        entry["rattle_speedup"] = bootstrap_ratio_ci(times_ms["stock"], times_ms["rattle"], seed=seed)
        entry["backport_speedup"] = bootstrap_ratio_ci(times_ms["stock"], times_ms["backport"], seed=seed + 1)
        gate_m[wid] = entry

    return gate_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path(__file__).resolve().parent / "work")
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--gate-r-worker", type=str, default=None)
    args = ap.parse_args()

    if args.gate_r_worker:
        lib_path = args.work_dir / f"install-{args.gate_r_worker}/lib/libcorrect.so"
        res = run_gate_r_worker(args.gate_r_worker, lib_path, iters_viterbi=200, iters_rs=2000, rounds=args.rounds)
        print(json.dumps(res))
        return

    demo_dir = Path(__file__).resolve().parent
    print(f"[1/4] Generating deterministic {args.frames}-frame GOES LRIT CCSDS soft-symbol streams...")
    clean_path, noisy_path, truth_path = generate_goes_streams(args.work_dir, n_frames=args.frames)
    streams = {
        f"lrit_clean_{args.frames}f": clean_path,
        f"lrit_noisy_{args.frames}f": noisy_path,
    }

    print(f"[2/4] Running Gate R (direct C ABI kernels, {args.rounds} rounds, CPU 0)...")
    gate_r = run_gate_r(args.work_dir, rounds=args.rounds)
    for k, v in gate_r.items():
        print(
            f"  {k:30s}: stock={v['stock_us']:7.2f} us | "
            f"rattle={v['rattle_us']:6.2f} us ({v['rattle_speedup']['median']:.2f}x) | "
            f"backport={v['backport_us']:6.2f} us ({v['backport_speedup']['median']:.2f}x)"
        )

    print("[3/4] Running Gate P (profiled kernel share f + Amdahl prediction)...")
    gate_p = run_gate_p(args.work_dir, streams, gate_r)
    for wid, v in gate_p.items():
        print(
            f"  {wid}: f_total={v['f_total']*100:.1f}% "
            f"(viterbi={v['f_viterbi']*100:.1f}%, conv_enc={v['f_conv_encode']*100:.1f}%, rs={v['f_rs_decode']*100:.1f}%) "
            f"-> Amdahl pred: rattle={v['amdahl_pred']['rattle']:.2f}x, backport={v['amdahl_pred']['backport']:.2f}x"
        )

    print(f"[4/4] Running Gate M (unmodified goestools packetdump, {args.rounds} interleaved rounds, CPU 0)...")
    gate_m = run_gate_m(args.work_dir, streams, truth_path, args.frames, args.rounds, args.seed)
    for wid, v in gate_m.items():
        s = v["arms"]["stock"]
        r = v["arms"]["rattle"]
        b = v["arms"]["backport"]
        rs = v["rattle_speedup"]
        bs = v["backport_speedup"]
        print(
            f"  {wid}: stock={s['median_ms']:.2f} ms ({s['msym_per_sec']:.2f} MSym/s) | "
            f"rattle={r['median_ms']:.2f} ms ({rs['median']:.2f}x [{rs['ci95_lo']:.2f}..{rs['ci95_hi']:.2f}], {r['msym_per_sec']:.2f} MSym/s) | "
            f"backport={b['median_ms']:.2f} ms ({bs['median']:.2f}x [{bs['ci95_lo']:.2f}..{bs['ci95_hi']:.2f}], {b['msym_per_sec']:.2f} MSym/s) | "
            f"diff_bytes={v['diff_bytes_vs_truth']}"
        )

    # Capture ldd verification for packetdump across arms
    ldd_info = {}
    for arm in ["stock", "rattle", "backport"]:
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = str(args.work_dir / f"install-{arm}/lib")
        ldd_out = subprocess.check_output(["ldd", str(args.work_dir / "bin/packetdump")], env=env, text=True)
        ldd_info[arm] = [ln.strip() for ln in ldd_out.splitlines() if "correct" in ln or "rattle" in ln]

    payload = {
        "dependent": "pietern/goestools",
        "dependent_commit": "80ece1a7ab8a93fb5dfa50d47387ae7c4a8f2a73",
        "libcorrect_submodule_commit": "a3c8890b43486822900a2c65a33701fe35bdc0e2",
        "host": read_cpu_info(),
        "protocol": {
            "rounds": args.rounds,
            "frames": args.frames,
            "seed": args.seed,
            "cpu_pin": "taskset -c 0",
            "ci_method": "bootstrap_10000_median_ratio_95pct",
        },
        "ldd": ldd_info,
        "gate_r": gate_r,
        "gate_p": gate_p,
        "gate_m": gate_m,
    }
    out_json = demo_dir / "results.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
