#!/bin/bash
# B: timing of the HIP port on the AMD R9700 after the correctness matrix (start with nohup)
tag=$1; cd ~/sgm/runs/$tag || exit 1
J="srun -p amd -N1 -n1 -c2 --gres=gpu:amd:1 -t 5"
while ! grep -q ALLDONE runAmdC_done.txt 2>/dev/null; do sleep 30; done
for seed in 71 72 73; do
  AMD_SETS="cones moto128" $J bash jobT.sh $tag amd $seed > jobT_amd_a_$seed.log 2>&1; echo "jobT amd_a $seed rc=$? $(grep -c '^rc=0' jobT_amd_a_$seed.log) ok, $(grep -c '^rc=[1-9]' jobT_amd_a_$seed.log) bad" >> runAmdT_done.txt
  AMD_SETS="motofull" $J bash jobT.sh $tag amd $seed > jobT_amd_b_$seed.log 2>&1; echo "jobT amd_b $seed rc=$? $(grep -c '^rc=0' jobT_amd_b_$seed.log) ok, $(grep -c '^rc=[1-9]' jobT_amd_b_$seed.log) bad" >> runAmdT_done.txt
done
for seed in 71 72 73; do $J bash jobT.sh $tag amdd $seed > jobT_amdd_$seed.log 2>&1; echo "jobT amdd $seed rc=$? $(grep -c '^rc=0' jobT_amdd_$seed.log) ok, $(grep -c '^rc=[1-9]' jobT_amdd_$seed.log) bad" >> runAmdT_done.txt; done
echo ALLDONE >> runAmdT_done.txt
