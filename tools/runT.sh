#!/bin/bash
# remote driver: quick r5 sanity sections of jobC, then three independent timing batches, CPU timing. Start with nohup.
tag=$1; cd ~/sgm/runs/$tag || exit 1
J="srun -p nvidia -N1 -n1 -c2 --gres=gpu:nvidia:1 -t 5"
for sec in 1 3 4c 6; do $J bash jobC.sh $tag $sec > jobC_$sec.log 2>&1; echo "jobC $sec rc=$? $(tail -1 jobC_$sec.log)" >> runT_done.txt; done
for seed in 1 2 3; do
  for part in main sweep; do $J bash jobT.sh $tag $part $seed > jobT_${part}_$seed.log 2>&1; echo "jobT $part $seed rc=$? $(grep -c '^rc=0' jobT_${part}_$seed.log) ok, $(grep -c '^rc=[1-9]' jobT_${part}_$seed.log) bad" >> runT_done.txt; done
done
for part in cpu1 cpu2 cpu3; do $J bash jobT.sh $tag $part > jobT_$part.log 2>&1; echo "jobT $part rc=$? $(grep -c '^rc=0' jobT_$part.log) ok" >> runT_done.txt; done
echo ALLDONE >> runT_done.txt
