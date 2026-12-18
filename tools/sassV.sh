#!/bin/bash
# Static count of global loads in the Q=2 on-the-fly half2 kernels (VEC 0 = W5, 1 = W5v, 2 = W5v2) of this build.
cd ~/sgm/runs/$1 || exit 1; export PATH=/usr/local/cuda/bin:$PATH
for vec in 0 1 2; do for q in 1 2; do f="_Z13agg_h2_kernelILi32ELi${q}ELb1ELb0ELi1ELi${vec}EEv7AggArgs"
  cuobjdump -sass -fun "$f" sgm > sass_v.txt 2>/dev/null || cuobjdump -sass sgm | awk -v f="$f" '$0 ~ "Function : "f"$"{p=1;next} /Function :/{p=0} p' > sass_v.txt
  echo "SASS Q=$q VEC=$vec: LDG.128 $(grep -c 'LDG.E.128' sass_v.txt)  LDG.64 $(grep -c 'LDG.E.64' sass_v.txt)  LDG(all) $(grep -c 'LDG' sass_v.txt)  lines $(wc -l < sass_v.txt)"
done; done
