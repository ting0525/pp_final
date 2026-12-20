cd ~/sgm/runs/$1; B=./sgm; D=~/sgm/data
for L in 32 16 8; do for v in W5 W6 W5t; do for s in tiny cones; do mkdir -p out/x; $B $D/$s $v 2 --lanes $L --dump out/x > out/log.txt 2>&1; echo "$v L$L $s: $(grep -E 'MISM|FAIL|no kernel' out/log.txt) $(python3 ~/sgm/compare.py $D/$s out/x | grep -E '結果')"; rm -rf out/x; done; done; done
for s in teddy moto128 motofull; do for L in 32 16 8; do for v in W5 W6 W5t; do $B $D/$s $v 20 --lanes $L 2>&1 | grep -E "^gpu|MISM|no kernel|aggregation" | sed -E 's/  check.*//' | tr '\n' ' '; echo; done; done; done
