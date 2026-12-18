#!/bin/bash
# generate reference disparities for the sweep sets with the C++ CPU version (they have no Python reference)
cd ~/sgm/runs/$1 || exit 1; export OMP_NUM_THREADS=2
for s in $(cd ~/sgm/data && ls -d sw_*); do
  rm -rf out/ref; mkdir -p out/ref
  ./sgm ~/sgm/data/$s cpu --noref --dump out/ref | grep -E "^cpu|check" || exit 1
  cp out/ref/disp_left.i16 out/ref/disp_right.i16 out/ref/disp_final.i16 ~/sgm/data/$s/
  (cd ~/sgm/data/$s && sha256sum disp_left.i16 disp_right.i16 disp_final.i16 | sed "s/^/$s /")
done
rm -rf out/ref
