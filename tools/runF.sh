#!/bin/bash
# Freeze driver: one consistent batch of every version (start with nohup). CPU timings come from r5 (CPU code unchanged since r4).
tag=$1; cd ~/sgm/runs/$tag || exit 1
J="srun -p nvidia -N1 -n1 -c2 --gres=gpu:nvidia:1 -t 5"
export VERS_7C="W5v W5v2"
$J bash jobC.sh $tag 7c > jobC_7c.log 2>&1; echo "jobC 7c rc=$? $(tail -1 jobC_7c.log)" >> runF_done.txt
for seed in 41 42 43; do for part in main sweep; do
  $J bash jobT.sh $tag $part $seed > jobT_${part}_$seed.log 2>&1
  echo "jobT $part $seed rc=$? $(grep -c '^rc=0' jobT_${part}_$seed.log) ok, $(grep -c '^rc=[1-9]' jobT_${part}_$seed.log) bad" >> runF_done.txt
done; done
$J bash jobN.sh $tag ncuF > jobN_ncuF.log 2>&1; echo "jobN ncuF rc=$?" >> runF_done.txt
echo ALLDONE >> runF_done.txt
