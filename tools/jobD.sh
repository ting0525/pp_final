#!/bin/bash
# D (REVIEW_NEXT_20261217 §1): nsys timelines of W2 / W3 / W3s / libSGM with the FROZEN binary.
# usage (on gpu4): bash jobD.sh <tag> <set> <items...>   items: W2 W3 W3s lib
# Writes nsys/<set>_<item>.nsys-rep plus the GPU-trace and API-trace CSVs next to it.
set -u -o pipefail
tag=$1; set=$2; shift 2; cd ~/sgm/runs/$tag || exit 1
B=./sgm; DD=~/sgm/data; LIB=~/sgm/libsgm_bench
NSYS=$(ls -d /opt/nvidia/nsight-systems/*/bin/nsys /usr/local/cuda/bin/nsys 2>/dev/null | head -1); [ -x "$NSYS" ] || NSYS=nsys
echo "# jobD $set $(date -u +%FT%TZ) binary $(sha256sum sgm | cut -c1-12) lib $(sha256sum $LIB | cut -c1-12) host $(hostname) job ${SLURM_JOB_ID:-none} nsys $($NSYS --version 2>&1 | head -1)"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,temperature.gpu --format=csv,noheader
mkdir -p nsys tmpn; export TMPDIR=$PWD/tmpn
for v in "$@"; do
  o=nsys/${set}_$v; rm -f $o.nsys-rep $o.sqlite $o*.csv
  case $v in lib) cmd="$LIB $DD/$set 3" ;; *) cmd="$B $DD/$set $v 3" ;; esac
  echo "### $set $v : $cmd"
  $NSYS profile -t cuda --cuda-event-trace=false -s none --cpuctxsw=none -o $o -f true $cmd 2>&1 | grep -vE "^(data |  samples)" | tail -12
  echo "profile rc=$?"
  $NSYS stats -r cuda_gpu_trace,cuda_api_trace -f csv -o $o $o.nsys-rep > /dev/null 2>&1; echo "stats rc=$? $(ls $o*.csv 2>/dev/null | tr '\n' ' ')"
  rm -f $o.sqlite
done
