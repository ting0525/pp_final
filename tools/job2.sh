cd ~/sgm/runs/$1; B=./sgm; D=~/sgm/data; export OMP_NUM_THREADS=2
if [ ! -f $D/motofull/disp_final.i16 ]; then
  T=/tmp/sgm_$USER; mkdir -p $T; $B $D/motofull cpu --dump $T | grep -E "cpu|quality"
  cp $T/disp_*.i16 $D/motofull/; sha256sum $T/C.u8 $T/S.u16 | sed "s#$T/##" > $D/motofull/sha256.txt; (cd $D/motofull; sha256sum disp_*.i16 >> sha256.txt); rm -rf $T
fi
for s in moto128 moto144 motofull; do for v in W0 W1 W2 W3 W3s W4 W0t W4t; do $B $D/$s $v 20 | grep -E "^gpu|MISM|check: [AF]"; done; done
