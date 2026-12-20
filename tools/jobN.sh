#!/bin/bash
# R5 counters and an old-vs-new binary check. One part per 5-minute job.
# usage (on gpu4): bash jobN.sh <tag> <part>
#   ncuA : moto128 (D=128, 32 lanes x 4): W2 W3 W4 W5 W6 W7 W5t
#   ncuB : motofull (D=256, 32 lanes x 8): W3 W5 W6
#   ncuC : sw_2964x2000_d128 (same image as motofull, D=128): W3 W5 W6
#   ncuW : the WTA kernel of W5 on moto128, motofull, sw_2964x2000_d128
#   ab   : r3 binary vs this binary, same job, alternating 3 rounds (cones, moto128, motofull; W0 and W5)
cd ~/sgm/runs/$1 || exit 1; part=$2
echo "# jobN $part $(date -u +%FT%TZ) src $(sha256sum sgm.cu | cut -c1-12) binary $(sha256sum sgm | cut -c1-12) job ${SLURM_JOB_ID:-none}"
case $part in
  ncuA) bash ncu3.sh $1 moto128 "W2 W3 W4 W5 W6 W7 W5t" ;;
  ncuB) bash ncu3.sh $1 motofull "W3 W5 W6" ;;
  ncuC) bash ncu3.sh $1 sw_2964x2000_d128 "W3 W5 W6" ;;
  ncuW) bash ncu3.sh $1 moto128 "W5" wta_; bash ncu3.sh $1 motofull "W5" wta_; bash ncu3.sh $1 sw_2964x2000_d128 "W5" wta_ ;;
  ncuD) bash ncu3.sh $1 motofull "W5 W8 W8b"; bash ncu3.sh $1 moto128 "W8" ;;
  ncuV) bash ncu3.sh $1 motofull "W5 W5v"; bash ncu3.sh $1 moto128 "W5 W5v" ;;
  ncuV2) bash ncu3.sh $1 moto144 "W5 W5v W5v2"; bash ncu3.sh $1 sw_1482x1000_d192 "W5 W5v2" ;;
  ncuF) bash ncu3.sh $1 motofull "W5v2"; bash ncu3.sh $1 moto128 "W5v2"; bash ncu3.sh $1 cones "W5 W5v2 W6" ;;
  ncuL1) bash ncuL.sh $1 motofull "W5 W5v W5v2"; bash sassV.sh $1 ;;
  ncuL2) bash ncuL.sh $1 moto144 "W5 W5v W5v2" ;;
  ab)
    OLD=~/sgm/runs/r3/sgm; echo "old binary $(sha256sum $OLD | cut -c1-12) (r3 source 9129863ec5ed)"
    for k in 1 2 3; do for s in cones moto128 motofull; do for v in W0 W5; do
      echo "### $s $v old"; $OLD ~/sgm/data/$s $v 20 | grep -E "^gpu"
      echo "### $s $v new"; ./sgm ~/sgm/data/$s $v 20 | grep -E "^gpu"
    done; done; done ;;
esac
echo "# end $(date -u +%FT%TZ)"
