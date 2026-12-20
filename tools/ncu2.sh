cd ~/sgm/runs/$1; D=~/sgm/data; export PATH=/usr/local/cuda/bin:$PATH
for v in $2; do
ncu -k regex:"agg_" --launch-count 1 --metrics regex:"smsp__average_warps_issue_stalled_.*_per_issue_active\.ratio",regex:"sm__inst_executed_pipe_.*\.avg\.pct_of_peak_sustained_active",smsp__inst_executed.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum,lts__t_bytes.sum --csv --page raw ./sgm $D/$3 $v 1 > ncu2_${v}_$3.csv 2>/dev/null
echo "== $v $3"; python3 - ncu2_${v}_$3.csv <<'PY'
import csv,sys
L=open(sys.argv[1]).read().splitlines(); i=next(k for k,l in enumerate(L) if l.startswith('"ID"'))
R=list(csv.reader(L[i:])); h,u,v=R[0],R[1],R[2]
out=[]
for a,b,c in zip(h,u,v):
  if a.startswith(("smsp__average","sm__inst","smsp__inst","dram","lts","sm__warps","gpu__")):
    try: x=float(c.replace(',',''))
    except: continue
    if 'stalled' in a and x<0.3: continue
    if 'pipe' in a and x<3: continue
    out.append((a.replace('smsp__average_warps_issue_stalled_','stall_').replace('_per_issue_active.ratio','').replace('sm__inst_executed_pipe_','pipe_').replace('.avg.pct_of_peak_sustained_active','%'),x,b))
for a,x,b in sorted(out): print(f"{a:40s} {x:,.2f} {b}")
PY
done
