#!/bin/bash
# R7b driver: correctness for W5v2, three timing batches, counters (start with nohup)
tag=$1; cd ~/sgm/runs/$tag || exit 1
J="srun -p nvidia -N1 -n1 -c2 --gres=gpu:nvidia:1 -t 5"
export VERS="W5 W5v2" V5="W5 W5v2" VERS_7B="W5v2" VS="W5 W5v W5v2"
for sec in 1 3 4a 4b 4c 5 7b; do $J bash jobC.sh $tag $sec > jobC_$sec.log 2>&1; echo "jobC $sec rc=$? $(tail -1 jobC_$sec.log)" >> run7b_done.txt; done
for seed in 31 32 33; do $J bash jobT.sh $tag cmp $seed > jobT_cmp_$seed.log 2>&1; echo "jobT cmp $seed rc=$? $(grep -c '^rc=0' jobT_cmp_$seed.log) ok, $(grep -c '^rc=[1-9]' jobT_cmp_$seed.log) bad" >> run7b_done.txt; done
$J bash jobN.sh $tag ncuV2 > jobN_ncuV2.log 2>&1; echo "jobN ncuV2 rc=$?" >> run7b_done.txt
echo ALLDONE >> run7b_done.txt
