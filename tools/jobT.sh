#!/bin/bash
# R5 timing (after Codex REVIEW_PLAN_20261217 P1-15, P2-6, P2-9). One part per 5-minute job.
# usage (on gpu4): bash jobT.sh <tag> <part> <seed>
#   main  : cones, moto128, motofull x {all W versions, libSGM plain, libSGM symmetric}, order shuffled with <seed>
#   sweep : W5, W6, libSGM plain on the size / D sweep, order shuffled with <seed>
#   cpu1 / cpu2 / cpu3 : CPU reference, 1 and 2 threads (the QoS allows 2 CPUs per job)
# Every line keeps the raw samples; the order actually run is printed.
set -u -o pipefail
tag=$1; part=$2; seed=${3:-1}; cd ~/sgm/runs/$tag || exit 1
B=./sgm; DD=~/sgm/data; LIB=~/sgm/libsgm_bench
echo "# jobT $part seed $seed $(date -u +%FT%TZ) src $(sha256sum $(ls sgm.cu sgm_hip.cpp 2>/dev/null | head -1) | cut -c1-12) binary $(sha256sum sgm | cut -c1-12) lib $(sha256sum $LIB | cut -c1-12) host $(hostname) job ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null
command -v rocm-smi > /dev/null && echo "# amd visible ${ROCR_VISIBLE_DEVICES:-?} ${HIP_VISIBLE_DEVICES:-}" && rocm-smi --showproductname --showtemp --showpower --showclocks 2>/dev/null | grep -E "Card Series|sclk|mclk|Temperature \(Sensor edge|Power" | head -12
echo "# other jobs on the node: $(squeue -h -w $(hostname) -o "%u:%b:%C" 2>/dev/null | grep -v "^$USER:" | tr "\n" " ")"
shuf_seed() { shuf --random-source=<(openssl enc -aes-256-ctr -pass pass:$seed -nosalt </dev/zero 2>/dev/null); }
one() {  # one <set> <item>
  local s=$1 v=$2
  case $v in
    lib) $LIB $DD/$s 20 ;;
    libsym) $LIB $DD/$s 20 sym ;;
    *) $B $DD/$s $v 20 | grep -vE "^data " ;;
  esac
  echo "rc=$?"
}
case $part in
main)
  for s in cones moto128 motofull; do
    order=$(printf "%s\n" W0 W1 W2 W3 W3s W4 W0t W4t W5 W6 W5t W6t W7 W5v W5v2 lib libsym | shuf_seed | tr '\n' ' ')
    echo "## $s order: $order"
    for v in $order; do echo "### $s $v"; one $s $v; done
  done ;;
sweep)
  items=""
  for s in sw_372x251_d128 sw_740x499_d128 moto128 sw_2224x1501_d128 sw_2964x2000_d128 sw_1482x1000_d64 moto144 sw_1482x1000_d192 sw_1482x1000_d256; do
    for v in W5 W6 W5v2 lib; do case $s:$v in *144:lib|*192:lib) continue ;; esac; items="$items $s:$v"; done
  done
  order=$(printf "%s\n" $items | shuf_seed | tr '\n' ' ')
  echo "## sweep order: $order"
  for it in $order; do s=${it%%:*}; v=${it##*:}; echo "### $s $v"; one $s $v; done ;;
w8)     # R6: W8 / W8b (launch bounds) against W5, W6 and libSGM on every D
  items=""
  for s in cones moto128 moto144 sw_1482x1000_d192 sw_1482x1000_d256 sw_2964x2000_d128 motofull; do
    for v in W5 W8 W8b W6 lib; do case $s:$v in *144:lib|*192:lib) continue ;; esac; items="$items $s:$v"; done
  done
  order=$(printf "%s\n" $items | shuf_seed | tr '\n' ' ')
  echo "## w8 order: $order"
  for it in $order; do s=${it%%:*}; v=${it##*:}; echo "### $s $v"; one $s $v; done ;;
cmp)    # A/B of the versions in $VS (plus libSGM) on every D; order shuffled with <seed>
  items=""
  for s in cones moto128 moto144 sw_1482x1000_d192 sw_1482x1000_d256 sw_2964x2000_d128 motofull; do
    for v in $VS lib; do case $s:$v in *144:lib|*192:lib) continue ;; esac; items="$items $s:$v"; done
  done
  order=$(printf "%s\n" $items | shuf_seed | tr '\n' ' ')
  echo "## cmp ($VS) order: $order"
  for it in $order; do s=${it%%:*}; v=${it##*:}; echo "### $s $v"; one $s $v; done ;;
w9)     # REVIEW_NEXT A: W9 (atomic S) against its controls, same build, order shuffled with <seed>
  items=""
  for s in cones moto128 motofull; do for v in W1 W9q W9 W9w W2 W3 W5v2; do items="$items $s:$v"; done; done
  order=$(printf "%s\n" $items | shuf_seed | tr '\n' ' ')
  echo "## w9 order: $order"
  for it in $order; do s=${it%%:*}; v=${it##*:}; echo "### $s $v"; one $s $v; done ;;
w9d)    # W9 on the D sweep (D = 64 ... 256 at 1482x1000), with W1 / W3 / W5v2
  items=""
  for s in sw_1482x1000_d64 moto144 sw_1482x1000_d192 sw_1482x1000_d256; do for v in W1 W9 W9w W3 W5v2; do items="$items $s:$v"; done; done
  order=$(printf "%s\n" $items | shuf_seed | tr '\n' ' ')
  echo "## w9d order: $order"
  for it in $order; do s=${it%%:*}; v=${it##*:}; echo "### $s $v"; one $s $v; done ;;
amd)    # B: the HIP port on the AMD R9700, the main line and W9w, order shuffled with <seed>
  items=""
  for s in ${AMD_SETS:-cones moto128 motofull}; do for v in W0 W1 W2 W3 W3s W5 W5v2 W9 W9w; do items="$items $s:$v"; done; done
  order=$(printf "%s\n" $items | shuf_seed | tr '\n' ' ')
  echo "## amd order: $order"
  for it in $order; do s=${it%%:*}; v=${it##*:}; echo "### $s $v"; one $s $v; done ;;
amdd)   # B: D sweep at 1482x1000 on the AMD R9700
  items=""
  for s in sw_1482x1000_d64 moto128 moto144 sw_1482x1000_d192 sw_1482x1000_d256; do for v in W3 W5 W5v2 W9w; do items="$items $s:$v"; done; done
  order=$(printf "%s\n" $items | shuf_seed | tr '\n' ' ')
  echo "## amdd order: $order"
  for it in $order; do s=${it%%:*}; v=${it##*:}; echo "### $s $v"; one $s $v; done ;;
cpu1)   # small and middle sizes, 1 cold + 3 warm runs
  for s in cones sw_372x251_d128 sw_740x499_d128; do for t in 1 2; do echo "### $s cpu threads $t"; OMP_NUM_THREADS=$t $B $DD/$s cpu 3 | grep -vE "^data "; echo "rc=$?"; done; done ;;
cpu2)   # moto128 (1482x1000x128)
  for t in 1 2; do echo "### moto128 cpu threads $t"; OMP_NUM_THREADS=$t $B $DD/moto128 cpu 3 | grep -vE "^data "; echo "rc=$?"; done ;;
cpu3)   # the largest sets, 1 cold + 3 warm (REVIEW_IMPL P2-G), 2 threads only (1 thread would exceed the 5-minute job)
  for s in sw_2964x2000_d128 motofull; do echo "### $s cpu threads 2"; OMP_NUM_THREADS=2 $B $DD/$s cpu 3 | grep -vE "^data "; echo "rc=$?"; done ;;
esac
nvidia-smi --query-gpu=clocks.sm,temperature.gpu --format=csv,noheader
echo "# end $(date -u +%FT%TZ)"
