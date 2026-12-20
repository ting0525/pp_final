#!/usr/bin/env bash
# ==============================================================================
# NTHU Parallel Programming Final Project — Unified Live Demo (V + W + libSGM)
# Run on gpu4 inside an interactive RTX 5090 node:
#   srun -p nvidia --gres=gpu:nvidia:1 --mem=16G -t 00:05:00 --pty bash
#   cd ~/sgm-pp && bash scripts/demo_all.sh
# ==============================================================================
set -euo pipefail

export PATH="/usr/local/cuda/bin:$PATH"
LEFT="data/motorcycle_half/im0.png"
RIGHT="data/motorcycle_half/im1.png"
GT="data/motorcycle_half/disp0.pfm"
W_DIR="data/w_moto_half"

echo "======================================================================"
echo "  NTHU PP Final Demo: SGM Stereo Matching (V-Series + W-Series + libSGM)"
echo "  Dataset: Motorcycle Half (1482x1000, D=128, 8 paths)"
echo "======================================================================"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 0. Auto-build all binaries if missing
echo ""
echo "[Step 0] Checking / building binaries (sgm_cpu, sgm_gpu, sgm_w, png_to_u8)..."
make all gpu w_gpu -j8 >/dev/null
if [[ ! -f "$W_DIR/meta.txt" ]]; then
    ./build/png_to_u8 "$LEFT" "$RIGHT" 128 "$W_DIR"
fi

# 1. Bit-exact Verification (0-diff)
echo ""
echo "----------------------------------------------------------------------"
echo "[Act 1] Correctness Verification (100% Bit-Exact, 0-diff)"
echo "----------------------------------------------------------------------"
./build/test_unit
./build/sgm_gpu --version v1c --left "$LEFT" --right "$RIGHT" --D 128 --warmup 0 --iters 1 --verify
./build/sgm_w selftest

# 2. CPU Baseline
echo ""
echo "----------------------------------------------------------------------"
echo "[Act 2] CPU Baseline (EPYC 9654): V0 (1T Scalar) vs V4 (8T AVX-512)"
echo "----------------------------------------------------------------------"
echo ">>> Running CPU V0 (1-thread scalar, ~3.6s)..."
./build/sgm_cpu --version v0 --left "$LEFT" --right "$RIGHT" --D 128 --iters 1 --gt "$GT" --gt-scale 1
echo ">>> Running CPU V4 (8-thread OpenMP + AVX-512, ~0.55s)..."
./build/sgm_cpu --version v4 --threads 8 --left "$LEFT" --right "$RIGHT" --D 128 --iters 1 --verify

# 3. Tim's V-Series (S-accumulation & 4-pass merged sweep investigation)
echo ""
echo "----------------------------------------------------------------------"
echo "[Act 3] Tim's V-Series (GPU S-Accumulation & 4-Pass Merge Analysis)"
echo "----------------------------------------------------------------------"
for ver in v1a v1b v1c v3c; do
    echo ">>> GPU $ver:"
    ./build/sgm_gpu --version "$ver" --left "$LEFT" --right "$RIGHT" --D 128 \
        --warmup 3 --iters 10 --gt "$GT" --gt-scale 1
done

echo ">>> 170-SM Wave Quantization demo (V2b K=16: Wb=8 [2 waves] vs Wb=9 [1 wave]):"
./build/sgm_gpu --version v2b --left "$LEFT" --right "$RIGHT" --D 128 --K 16 --Wb 8 --warmup 3 --iters 10
./build/sgm_gpu --version v2b --left "$LEFT" --right "$RIGHT" --D 128 --K 16 --Wb 9 --warmup 3 --iters 10

# 4. Chiu's W-Series (1-warp register-only, write-only 1B L, half2 + vec load)
echo ""
echo "----------------------------------------------------------------------"
echo "[Act 4] Chiu's W-Series (Write-Only 1B L + Single-Launch 8-Dir + half2)"
echo "----------------------------------------------------------------------"
for ver in W0 W1 W2 W3 W5 W5v2 W9w; do
    echo ">>> GPU $ver:"
    ./build/sgm_w "$W_DIR" "$ver" 10 --noref
done

# 5. Open-source libSGM Baseline
if [[ -x ./build/bench_libsgm ]]; then
    echo ""
    echo "----------------------------------------------------------------------"
    echo "[Act 5] Industry Open-Source Baseline: Fixstars libSGM"
    echo "----------------------------------------------------------------------"
    ./build/bench_libsgm --left "$LEFT" --right "$RIGHT" --D 128 --paths 8 \
        --warmup 3 --iters 10 --gt "$GT" --gt-scale 1
fi

echo ""
echo "======================================================================"
echo "  Demo Complete! V0 (3648ms) -> V1c (6.62ms) -> W5v2 (2.52ms) == libSGM"
echo "======================================================================"
