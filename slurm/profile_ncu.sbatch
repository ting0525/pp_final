#!/usr/bin/env bash
#SBATCH -p nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --mem=12G
#SBATCH -t 00:05:00
#SBATCH -J sgm_m6_ncu
#SBATCH -o results/m6_ncu_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

if type module >/dev/null 2>&1; then
    module load cuda nsight-compute || true
fi
export PATH="/usr/local/cuda/bin:$PATH"

which ncu
ncu --version

METRICS="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"

profile_ver() {
    local tag="$1"
    shift
    echo "=== NCU PROFILE: $tag ==="
    ncu --csv --metrics "$METRICS" --launch-count 40 "$@"
}

# Profile motorcycle_half (1482x1000, D=128) with warmup=0, iters=1
COMMON="--left data/motorcycle_half/im0.png --right data/motorcycle_half/im1.png --D 128 --warmup 0 --iters 1"

profile_ver v1a ./build/sgm_gpu --version v1a $COMMON
profile_ver v1b ./build/sgm_gpu --version v1b $COMMON
profile_ver v1c ./build/sgm_gpu --version v1c $COMMON
profile_ver v2a_wb4 ./build/sgm_gpu --version v2a --K 1 --Wb 4 $COMMON
profile_ver v2b_k4_wb9 ./build/sgm_gpu --version v2b --K 4 --Wb 9 $COMMON
profile_ver v2b_k8_wb32 ./build/sgm_gpu --version v2b --K 8 --Wb 32 $COMMON
profile_ver v2c ./build/sgm_gpu --version v2c $COMMON
profile_ver v3_k8_wb32 ./build/sgm_gpu --version v3 --K 8 --Wb 32 $COMMON
profile_ver v3c ./build/sgm_gpu --version v3c $COMMON
profile_ver libsgm ./build/bench_libsgm --left data/motorcycle_half/im0.png --right data/motorcycle_half/im1.png --D 128 --paths 8 --warmup 0 --iters 1
