#!/bin/bash
# R6 driver: correctness for W8/W8b, three timing batches, counters (start with nohup)
tag=$1; cd ~/sgm/runs/$tag || exit 1
J="srun -p nvidia -N1 -n1 -c2 --gres=gpu:nvidia:1 -t 5"
export VERS="W5 W8 W8b" V5="W5 W8 W8b" VERS_7B="W8 W8b"
for sec in 1 3 4a 4b 4c 5 7b; do $J bash jobC.sh $tag $sec > jobC_$sec.log 2>&1; echo "jobC $sec rc=$? $(tail -1 jobC_$sec.log)" >> run6_done.txt; done
for seed in 11 12 13; do $J bash jobT.sh $tag w8 $seed > jobT_w8_$seed.log 2>&1; echo "jobT w8 $seed rc=$? $(grep -c '^rc=0' jobT_w8_$seed.log) ok, $(grep -c '^rc=[1-9]' jobT_w8_$seed.log) bad" >> run6_done.txt; done
$J bash jobN.sh $tag ncuD > jobN_ncuD.log 2>&1; echo "jobN ncuD rc=$?" >> run6_done.txt
echo ALLDONE >> run6_done.txt
