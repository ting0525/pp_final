#!/bin/bash
# B: correctness matrix of the HIP port on the AMD R9700 (same jobC sections, sanitizer skipped), start with nohup
tag=$1; cd ~/sgm/runs/$tag || exit 1
J="srun -p amd -N1 -n1 -c2 --gres=gpu:amd:1 -t 5"
export V9="W9q W9 W9w" V9B="W9 W9w"
G1="W0 W1 W2 W3 W3s W0t"; G2="W5 W6 W5t W6t W7"; G3="W5v W5v2 W9q W9 W9w"
one() { local name=$1 sec=$2; shift 2; env "$@" $J bash jobC.sh $tag $sec > jobC_$name.log 2>&1; echo "jobC $name rc=$? $(tail -1 jobC_$name.log)" >> runAmdC_done.txt; }
one 1 1
for g in 1 2 3; do eval v=\$G$g; one 3_g$g 3 VERS="$v"; done
for g in 1 2 3; do eval v=\$G$g; one 4a_g$g 4a VERS="$v"; one 4b_g$g 4b VERS="$v"; one 4c_g$g 4c VERS="$v"; done
one 5 5; one 6 6; one 8 8; one 9 9; one 9b 9b; one 9c 9c
echo ALLDONE >> runAmdC_done.txt
