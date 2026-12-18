cd ~/sgm/runs/$1; D=~/sgm/data; export PATH=/usr/local/cuda/bin:$PATH
for v in $2; do
ncu -k regex:"agg_kernel|wta_kernel" --launch-skip 0 --launch-count 2 --section SpeedOfLight --section Occupancy --section WarpStateStats --section MemoryWorkloadAnalysis --section LaunchStats --csv --page details ./sgm $D/$3 $v 1 > ncu_${v}_$3.csv 2>ncu_err.txt
echo "== $v $3"; python3 - ncu_${v}_$3.csv <<'PY'
import csv,sys
rows=list(csv.reader(open(sys.argv[1])))
h=rows[0]; ki=h.index('Kernel Name'); mi=h.index('Metric Name'); vi=h.index('Metric Value'); ui=h.index('Metric Unit'); ii=h.index('ID')
want=['Duration','DRAM Throughput','Memory Throughput','Compute (SM) Throughput','L2 Hit Rate','L1/TEX Hit Rate','Achieved Occupancy','Theoretical Occupancy','Registers Per Thread','Block Limit Registers','Warp Cycles Per Issued Instruction','Avg. Active Threads Per Warp','Waves Per SM','Dynamic Shared Memory Per Block']
for r in rows[1:]:
  if len(r)>vi and r[mi] in want: print(r[ii], r[ki][:40], r[mi], r[vi], r[ui])
PY
done
cat ncu_err.txt | head -5
