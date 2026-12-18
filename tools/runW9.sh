#!/bin/bash
# W9w correctness (jobC 9, 9b, 9c), then timing: 3 x w9 and 3 x w9d with W1 W9q W9 W9w W2 W3 W5v2 (start with nohup)
tag=$1; cd ~/sgm/runs/$tag || exit 1
J="srun -p nvidia -N1 -n1 -c2 --gres=gpu:nvidia:1 -t 5"
export V9=W9w V9B=W9w
for sec in 9 9b 9c; do $J bash jobC.sh $tag $sec > jobC_$sec.log 2>&1; echo "jobC $sec rc=$? $(tail -1 jobC_$sec.log)" >> runW9_done.txt; done
for part in w9 w9d; do for seed in 61 62 63; do $J bash jobT.sh $tag $part $seed > jobT_${part}_$seed.log 2>&1; echo "jobT $part $seed rc=$? $(grep -c '^rc=0' jobT_${part}_$seed.log) ok, $(grep -c '^rc=[1-9]' jobT_${part}_$seed.log) bad" >> runW9_done.txt; done; done
echo ALLDONE >> runW9_done.txt
