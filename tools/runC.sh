#!/bin/bash
# remote driver: run every jobC section as its own 5-minute job, one after another (start with nohup)
tag=$1; cd ~/sgm/runs/$tag || exit 1; shift
for sec in ${@:-1 2 3 4a 4b 4c 5 6 7a 7b 7c}; do
  srun -p nvidia -N1 -n1 -c2 --gres=gpu:nvidia:1 -t 5 bash jobC.sh $tag $sec > jobC_$sec.log 2>&1
  echo "section $sec rc=$? $(tail -1 jobC_$sec.log)" >> jobC_done.txt
done
echo ALLDONE >> jobC_done.txt
