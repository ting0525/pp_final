cd ~/sgm; D=~/sgm/data; B=runs/$1/sgm
for s in cones teddy moto128 motofull; do
  echo "== $s"; for k in 1 2; do ./libsgm_bench $D/$s 20; ./libsgm_bench $D/$s 20 sym; $B $D/$s W5 20 | grep -E "^gpu|quality" ; done
done
