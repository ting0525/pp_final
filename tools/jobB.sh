# timing log: every version on the larger sets, then libSGM and W5 interleaved
cd ~/sgm/runs/$1; B=./sgm; D=~/sgm/data
echo "# jobB $(date -u +%FT%TZ) binary $(sha256sum sgm.cu | cut -c1-12)"
for s in cones teddy moto128 moto144 motofull; do echo "## $s"; for v in W0 W1 W2 W3 W3s W4 W0t W4t W5 W6 W5t W6t W7; do $B $D/$s $v 20 | grep -E "^gpu|MISM|check:|quality|aggregation" | tr '\n' ' ' ; echo; done; done
for s in cones teddy moto128 motofull; do echo "## libSGM vs W5 $s"; for k in 1 2; do ~/sgm/libsgm_bench $D/$s 20; ~/sgm/libsgm_bench $D/$s 20 sym; $B $D/$s W5 20 | grep -E "^gpu"; done; done
