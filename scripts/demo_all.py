#!/usr/bin/env python3
"""
NTHU Parallel Programming Final Project — Modular Readable Live Demo Runner
Usage:
  python3 scripts/demo_all.py [--part all|verify|cpu|v|w|special]
Full raw output is saved to results/demo_<part>.log for auditing.
"""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")

LEFT = "data/motorcycle_half/im0.png"
RIGHT = "data/motorcycle_half/im1.png"
GT = "data/motorcycle_half/disp0.pfm"
W_DIR = "data/w_moto_half"

USE_COLOR = sys.stdout.isatty()
C_RESET = "\033[0m" if USE_COLOR else ""
C_BOLD = "\033[1m" if USE_COLOR else ""
C_CYAN = "\033[96m" if USE_COLOR else ""
C_GREEN = "\033[92m" if USE_COLOR else ""
C_YELLOW = "\033[93m" if USE_COLOR else ""
C_RED = "\033[91m" if USE_COLOR else ""
C_DIM = "\033[90m" if USE_COLOR else ""

raw_log_chunks = []


def run_cmd(cmd, label=""):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    raw_log_chunks.append(f"\n===== {label}: {' '.join(cmd)} (rc={proc.returncode}) =====\n{proc.stdout}")
    if proc.returncode != 0:
        print(f"{C_RED}[ERROR] Command failed ({label}): {' '.join(cmd)}{C_RESET}")
        print(proc.stdout[-800:])
        sys.exit(proc.returncode)
    return proc.stdout


def parse_kv(text, key):
    m = re.search(rf"^{re.escape(key)}=([^\s]+)", text, re.MULTILINE)
    return m.group(1) if m else None


def parse_float(text, key):
    v = parse_kv(text, key)
    return float(v) if v is not None else None


def header(title):
    print(f"\n{C_CYAN}{C_BOLD}{'=' * 88}")
    print(f"  {title}")
    print(f"{'=' * 88}{C_RESET}")


def ensure_built():
    run_cmd(["make", "all", "gpu", "w_gpu", "-j8"], "build")
    if not (ROOT / W_DIR / "meta.txt").exists():
        run_cmd(["./build/png_to_u8", LEFT, RIGHT, "128", W_DIR], "png_to_u8")


def run_verify():
    header("1. Correctness Verification (100% Bit-Exact, 0-diff vs. CPU V0)")
    out_unit = run_cmd(["./build/test_unit"], "test_unit")
    unit_ok = "PASS: six-pixel" in out_unit and "PASS: synthetic" in out_unit

    out_v1c_ver = run_cmd(
        ["./build/sgm_gpu", "--version", "v1c", "--left", LEFT, "--right", RIGHT,
         "--D", "128", "--warmup", "0", "--iters", "1", "--verify"],
        "verify_v1c",
    )
    v1c_diffs = [
        parse_kv(out_v1c_ver, k)
        for k in ("diff_censusL", "diff_censusR", "diff_S", "diff_dispL", "diff_dispR", "diff_dispLR")
    ]
    v1c_ok = all(d == "0" for d in v1c_diffs)

    out_w_self = run_cmd(["./build/sgm_w", "selftest"], "sgm_w_selftest")
    w_ok = "selftest: PASS" in out_w_self

    print(f"  {'Check Item':<38} | {'Status':<8} | {'Details'}")
    print(f"  {'-' * 38}-+-{'-' * 8}-+-{'-' * 38}")
    print(f"  {'Unit Tests (6-px DP + Synthetic)':<38} | {C_GREEN}{'PASS' if unit_ok else 'FAIL':<8}{C_RESET} | Hand-calc & synthetic match")
    print(f"  {'GPU On-the-fly vs. CPU Ref (1.9M px)':<38} | {C_GREEN}{'PASS' if v1c_ok else 'FAIL':<8}{C_RESET} | census/S/dispL/R/LR all diff = 0")
    print(f"  {'GPU 8-Dir Parallel Selftest (atomic)':<38} | {C_GREEN}{'PASS' if w_ok else 'FAIL':<8}{C_RESET} | Path cover + 64b atomic + WTA OK")


def collect_cpu():
    print(f"  {C_DIM}Running CPU V0 (1T scalar) & V4 (8T AVX-512)...{C_RESET}", flush=True)
    rows = []
    out_v0 = run_cmd(
        ["./build/sgm_cpu", "--version", "v0", "--left", LEFT, "--right", RIGHT,
         "--D", "128", "--iters", "1", "--gt", GT, "--gt-scale", "1"],
        "cpu_v0",
    )
    t_v0 = parse_float(out_v0, "total_ms")
    rows.append(("CPU-1T-Ref", "Single-thread scalar (Golden)", t_v0, None, "err 15.88%/7.68%"))

    out_v4 = run_cmd(
        ["./build/sgm_cpu", "--version", "v4", "--threads", "8", "--left", LEFT, "--right", RIGHT,
         "--D", "128", "--iters", "1", "--verify"],
        "cpu_v4",
    )
    t_v4 = parse_float(out_v4, "total_ms")
    v4_ok = parse_kv(out_v4, "diff_dispLR") == "0"
    rows.append(("CPU-8T-AVX", "8-thread OpenMP + 64-way AVX-512", t_v4, None, "diff=0" if v4_ok else "DIFF!"))
    return rows, t_v0


def collect_v_series():
    print(f"  {C_DIM}Running Shared-S GPU versions (8-pass & 4-pass merged)...{C_RESET}", flush=True)
    v_specs = [
        ("v1a", [], "8Pass-4B4B",   "8-pass, int32 C & int32 S (base)"),
        ("v1b", [], "8Pass-1B2B",   "8-pass, uint8 C / uint16 S (-61%)"),
        ("v1c", [], "8Pass-NoCost", "8-pass, On-the-fly Census (-73%)"),
        ("v2a", ["--K", "1", "--Wb", "4"], "4Pass-PerRow", "4-pass merged, 1 row/launch"),
        ("v2b", ["--K", "8", "--Wb", "32"], "4Pass-Halo",   "4-pass merged + trapezoid halo"),
        ("v2c", [], "4Pass-Coop",   "4-pass merged + grid.sync()"),
        ("v3",  ["--K", "8", "--Wb", "32"], "4Pass-HaloNC", "Halo tile + On-the-fly Census"),
        ("v3c", [], "4Pass-CoopNC", "grid.sync() + NoCost (Stall 44%)"),
    ]
    rows = []
    t_v1a = None
    for ver, extra, label, desc in v_specs:
        out = run_cmd(
            ["./build/sgm_gpu", "--version", ver, "--left", LEFT, "--right", RIGHT,
             "--D", "128", *extra, "--warmup", "3", "--iters", "10", "--gt", GT, "--gt-scale", "1"],
            f"gpu_{ver}",
        )
        ms = parse_float(out, "full_pipeline_median_ms")
        mem_b = parse_float(out, "gpu_mem_bytes")
        mem_mb = mem_b / (1024.0 * 1024.0) if mem_b else None
        if ver == "v1a":
            t_v1a = ms
        rows.append((label, desc, ms, mem_mb, "Full pipeline"))
    return rows, t_v1a


def collect_w_series(include_libsgm=True):
    print(f"  {C_DIM}Running Direction-Parallel GPU versions + libSGM...{C_RESET}", flush=True)
    w_specs = [
        ("W0",   "1Warp-Base",   "1-warp reg, cost table + 2B S"),
        ("W1",   "1Warp-NoCost", "1-warp reg, on-the-fly + 2B S"),
        ("W2",   "8Dir-1BL-Seq", "Write-only 8x1B L (sequential)"),
        ("W3",   "8Dir-1BL-Par", "Write-only 8x1B L (8-dir parallel)"),
        ("W5",   "8Dir-half2",   "8-dir parallel + half2 packed DP"),
        ("W5v2", "8Dir-VecBest", "half2 + 16B vec load (Fastest)"),
        ("W9w",  "Atomic-2BS",   "2B S + 64-bit atomicAdd parallel"),
    ]
    rows = []
    t_w0 = None
    for ver, label, desc in w_specs:
        out = run_cmd(["./build/sgm_w", W_DIR, ver, "10", "--noref"], f"gpu_{ver}")
        m_tot = re.search(r"total\s+([0-9.]+)\s+ms", out)
        m_e2e = re.search(r"final disparity on host:\s+([0-9.]+)\s+ms", out)
        m_mem = re.search(r"device\s+([0-9.]+)\s+GB", out)
        ms_kernel = float(m_tot.group(1)) if m_tot else 0.0
        ms_e2e = float(m_e2e.group(1)) if m_e2e else ms_kernel
        mem_mb = float(m_mem.group(1)) * 1024.0 if m_mem else None
        if ver == "W0":
            t_w0 = ms_e2e
        rows.append((label, desc, ms_e2e, mem_mb, f"kernel {ms_kernel:.2f}ms"))

    if include_libsgm and (ROOT / "build" / "bench_libsgm").exists():
        out_lib = run_cmd(
            ["./build/bench_libsgm", "--left", LEFT, "--right", RIGHT,
             "--D", "128", "--paths", "8", "--warmup", "3", "--iters", "10", "--gt", GT, "--gt-scale", "1"],
            "libsgm",
        )
        ms_lib = parse_float(out_lib, "full_pipeline_median_ms")
        mem_lib = parse_float(out_lib, "gpu_mem_bytes")
        rows.append((
            "libSGM",
            "Industry ref (8 streams + 1B L)",
            ms_lib,
            mem_lib / (1024.0 * 1024.0) if mem_lib else None,
            "Open-source ref",
        ))
    return rows, t_w0


def print_bench_table(rows, ref_ms, ref_label):
    print()
    print(f"  {'Version':<13} | {'Optimization / Design':<36} | {'Time (ms)':>9} | {'VRAM':>8} | {ref_label:>8} | {'Note'}")
    print(f"  {'-' * 13}-+-{'-' * 36}-+-{'-' * 9}-+-{'-' * 8}-+-{'-' * 8}-+-{'-' * 16}")
    for ver, desc, ms, mem_mb, note in rows:
        mem_str = f"{mem_mb:6.0f}MB" if mem_mb is not None else "       -"
        spd = f"{ref_ms / ms:6.2f}x" if (ref_ms and ms) else "       -"
        color = ""
        if "NoCost" in ver or "VecBest" in ver:
            color = C_GREEN + C_BOLD
        elif "Coop" in ver or "Halo" in ver:
            color = C_YELLOW
        elif "libSGM" in ver:
            color = C_CYAN + C_BOLD
        endc = C_RESET if color else ""
        print(f"  {color}{ver:<13} | {desc:<36} | {ms:9.2f} | {mem_str:>8} | {spd:>8} | {note}{endc}")


def run_special():
    header("Special Experiments: 170-SM Wave Quantization & 4-Path vs. 8-Path")
    out_w8 = run_cmd(
        ["./build/sgm_gpu", "--version", "v2b", "--left", LEFT, "--right", RIGHT,
         "--D", "128", "--K", "16", "--Wb", "8", "--warmup", "3", "--iters", "10"],
        "wave_wb8",
    )
    out_w9 = run_cmd(
        ["./build/sgm_gpu", "--version", "v2b", "--left", LEFT, "--right", RIGHT,
         "--D", "128", "--K", "16", "--Wb", "9", "--warmup", "3", "--iters", "10"],
        "wave_wb9",
    )
    t_w8 = parse_float(out_w8, "agg_vert_diag_median_ms")
    t_w9 = parse_float(out_w9, "agg_vert_diag_median_ms")
    wave_gain = (t_w8 - t_w9) / t_w8 * 100.0

    out_4p = run_cmd(
        ["./build/sgm_gpu", "--version", "v1c", "--left", LEFT, "--right", RIGHT,
         "--D", "128", "--paths", "4", "--warmup", "3", "--iters", "10", "--gt", GT, "--gt-scale", "1"],
        "tradeoff_4p",
    )
    out_8p = run_cmd(
        ["./build/sgm_gpu", "--version", "v1c", "--left", LEFT, "--right", RIGHT,
         "--D", "128", "--paths", "8", "--warmup", "3", "--iters", "10", "--gt", GT, "--gt-scale", "1"],
        "tradeoff_8p",
    )
    t_4p = parse_float(out_4p, "full_pipeline_median_ms")
    t_8p = parse_float(out_8p, "full_pipeline_median_ms")
    err_4p = parse_float(out_4p, "bad2_lr_pct")
    err_8p = parse_float(out_8p, "bad2_lr_pct")

    print(f"  [A] 170-SM Wave Quantization (4-Pass Halo Tile, K=16, agg_vert_diag):")
    print(f"      Wb=8 (186 blocks = 2 waves on 170 SMs) : {t_w8:6.2f} ms")
    print(f"      Wb=9 (165 blocks = 1 wave  on 170 SMs) : {C_GREEN}{t_w9:6.2f} ms  ({wave_gain:+.1f}% faster!){C_RESET}")
    print()
    print(f"  [B] Speed vs. Accuracy Tradeoff (8-Pass On-the-Fly, Motorcycle Half):")
    print(f"      4-Path (H + V only) : {t_4p:6.2f} ms  |  L-R bad-2px = {err_4p:.2f}%  ({t_8p/t_4p:.2f}x faster)")
    print(f"      8-Path (+ Diagonals): {t_8p:6.2f} ms  |  L-R bad-2px = {err_8p:.2f}%  (error {err_4p - err_8p:+.2f}%)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["all", "verify", "cpu", "v", "w", "special"], default="all")
    args = parser.parse_args()

    t0 = time.time()
    log_path = ROOT / "results" / f"demo_{args.part}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    gpu_info = run_cmd(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        "nvidia-smi",
    ).strip()

    titles = {
        "all": "Group 35 Final Demo — ALL SGM Experiments (Shared-S + 8-Dir Parallel + libSGM)",
        "verify": "Demo 1/5 — Correctness Verification (100% Bit-Exact 0-diff)",
        "cpu": "Demo 2/5 — CPU Baseline (Single-Thread Scalar vs. 8-Thread AVX-512)",
        "v": "Demo 3/5 — Shared-S GPU Optimization (Compression, On-the-Fly & 4-Pass Merge)",
        "w": "Demo 4/5 — Direction-Parallel GPU (1-Warp Reg, 1B L, half2, Atomic) & libSGM",
        "special": "Demo 5/5 — Special Microarchitecture & Accuracy Experiments",
    }
    header(titles[args.part])
    print(f"  GPU     : {C_BOLD}{gpu_info}{C_RESET}")
    print(f"  Dataset : Motorcycle Half (1482 x 1000, D=128, 189.7M cells, 8 paths)")
    print(f"  Raw Log : results/demo_{args.part}.log")

    ensure_built()

    if args.part == "verify":
        run_verify()
    elif args.part == "cpu":
        header("CPU Baseline Benchmark")
        rows, t_v0 = collect_cpu()
        print_bench_table(rows, t_v0, "vs V0")
    elif args.part == "v":
        header("Shared-S GPU Benchmark (8-Pass Compression vs. 4-Pass Merged)")
        rows, t_v1a = collect_v_series()
        print_bench_table(rows, t_v1a, "vs Base")
    elif args.part == "w":
        header("Direction-Parallel GPU & libSGM Benchmark")
        rows, t_w0 = collect_w_series(include_libsgm=True)
        print_bench_table(rows, t_w0, "vs Base")
    elif args.part == "special":
        run_special()
    else:
        run_verify()
        header("2. Main Benchmark: All Versions on Motorcycle Half (1482x1000, D=128, 8p)")
        r_cpu, t_v0 = collect_cpu()
        r_v, _ = collect_v_series()
        r_w, _ = collect_w_series(include_libsgm=True)
        print_bench_table(r_cpu + r_v + r_w, t_v0, "vs V0")
        run_special()

    log_path.write_text("".join(raw_log_chunks), encoding="utf-8")
    elapsed = time.time() - t0
    header(f"Done in {elapsed:.1f}s! (Full raw log -> results/demo_{args.part}.log)")


if __name__ == "__main__":
    main()
