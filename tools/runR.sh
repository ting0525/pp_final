#!/bin/bash
# REVIEW_IMPL follow-up driver on the frozen build (start with nohup): boundary tests, CPU with the frozen binary (large sets n=3), load counters.
tag=$1; cd ~/sgm/runs/$tag || exit 1
J="srun -p nvidia -N1 -n1 -c2 --gres=gpu:nvidia:1 -t 5"
$J bash jobC.sh $tag 8 > jobC_8.log 2>&1; echo "jobC 8 rc=$? $(tail -1 jobC_8.log)" >> runR_done.txt
for p in cpu1 cpu2 cpu3; do $J bash jobT.sh $tag $p 0 > jobT_$p.log 2>&1; echo "jobT $p rc=$? $(grep -c '^rc=0' jobT_$p.log) ok, $(grep -c '^rc=[1-9]' jobT_$p.log) bad" >> runR_done.txt; done
for p in ncuL1 ncuL2; do $J bash jobN.sh $tag $p > jobN_$p.log 2>&1; echo "jobN $p rc=$?" >> runR_done.txt; done
echo ALLDONE >> runR_done.txt
