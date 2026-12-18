cd ~/sgm/runs/$1; B=./sgm; D=~/sgm/data
export OMP_NUM_THREADS=2
echo "== cpu cross-check"
for s in tiny cones teddy moto128 moto144; do mkdir -p out/cpu_$s; $B $D/$s cpu --dump out/cpu_$s | grep -E "cpu|check|quality"; python3 ~/sgm/compare.py $D/$s out/cpu_$s | tail -4; done
echo "== gpu tiny/cones"
for v in W0 W1 W2 W3 W3s W4 W0t W4t; do for s in tiny cones; do mkdir -p out/${v}_$s; $B $D/$s $v 5 --dump out/${v}_$s | grep -E "^gpu|check|MISM"; python3 ~/sgm/compare.py $D/$s out/${v}_$s | grep -E "錯|結果"; done; done
rm -rf out
