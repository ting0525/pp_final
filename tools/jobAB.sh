#!/bin/bash
# same-job A/B of two builds: bash jobAB.sh <tagA> <tagB> "<sets>" "<versions>"; prints clocks before/after
A=~/sgm/runs/$1/sgm; B=~/sgm/runs/$2/sgm
echo "# jobAB $(date -u +%FT%TZ) A=$1 $(sha256sum $A | cut -c1-12) B=$2 $(sha256sum $B | cut -c1-12) job ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,power.draw,pstate --format=csv,noheader
for k in 1 2 3; do for s in $3; do for v in $4; do
  echo "### $s $v A"; $A ~/sgm/data/$s $v 20 --noref | grep -E "^gpu"
  echo "### $s $v B"; $B ~/sgm/data/$s $v 20 --noref | grep -E "^gpu"
done; done; done
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate --format=csv,noheader
