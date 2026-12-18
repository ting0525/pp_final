#!/bin/bash
# remote driver for jobN parts (start with nohup); waits for runT to finish first
tag=$1; cd ~/sgm/runs/$tag || exit 1
while ! grep -q ALLDONE runT_done.txt 2>/dev/null; do sleep 20; done
for part in ${PARTS:-ab ncuA ncuB ncuC ncuW}; do
  srun -p nvidia -N1 -n1 -c2 --gres=gpu:nvidia:1 -t 5 bash jobN.sh $tag $part > jobN_$part.log 2>&1
  echo "jobN $part rc=$?" >> runN_done.txt
done
echo ALLDONE >> runN_done.txt
