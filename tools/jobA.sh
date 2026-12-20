# correctness log: CPU cross-check vs Python references, and every GPU version on tiny/cones incl. the 8 L planes
cd ~/sgm/runs/$1; B=./sgm; D=~/sgm/data; export OMP_NUM_THREADS=2
echo "# jobA $(date -u +%FT%TZ) binary $(sha256sum sgm.cu | cut -c1-12) on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
for s in tiny cones teddy moto128 moto144; do mkdir -p out/cpu; echo "## cpu $s"; $B $D/$s cpu --dump out/cpu | grep -E "cpu|check|quality"; python3 ~/sgm/compare.py $D/$s out/cpu; rm -rf out/cpu; done
for v in W0 W1 W2 W3 W3s W4 W0t W4t W5 W6 W5t W6t W7; do for s in tiny cones; do mkdir -p out/x; echo "## $v $s"; $B $D/$s $v 3 --dump out/x | grep -E "check|MISM|aggregation"; python3 ~/sgm/compare.py $D/$s out/x; rm -rf out/x; done; done
