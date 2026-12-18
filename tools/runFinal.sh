#!/bin/bash
# REVIEW_RESULTS P1-2: jobC 9, 9b, 9c for W9q, W9 and W9w on one final binary (start with nohup)
tag=$1; cd ~/sgm/runs/$tag || exit 1
J="srun -p nvidia -N1 -n1 -c2 --gres=gpu:nvidia:1 -t 5"
export V9="W9q W9 W9w" V9B="W9 W9w"
for sec in 9 9b 9c; do $J bash jobC.sh $tag $sec > jobC_$sec.log 2>&1; echo "jobC $sec rc=$? $(tail -1 jobC_$sec.log)" >> final_done.txt; done
echo ALLDONE >> final_done.txt
