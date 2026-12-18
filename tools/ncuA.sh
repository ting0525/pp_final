#!/bin/bash
# REVIEW_NEXT P3-1: counters of the aggregation kernel(s) of ONE pipeline run for W1 / W9q / W9 / W9w
# (W1 and W9q: 8 launches, W9 and W9w: 1). Unavailable metrics are dropped and listed.
# usage (on gpu4): bash ncuA.sh <tag> <set> "<versions>"   -> ncuA_<v>_<set>.csv + one NCUA line per version
cd ~/sgm/runs/$1 || exit 1; S=$2; DD=~/sgm/data; export PATH=/usr/local/cuda/bin:$PATH
WANT="gpu__time_duration.sum smsp__inst_executed.sum smsp__inst_executed_op_global_red.sum smsp__inst_executed_op_global_ld.sum smsp__inst_executed_op_global_st.sum
l1tex__t_requests_pipe_lsu_mem_global_op_red.sum l1tex__t_sectors_pipe_lsu_mem_global_op_red.sum
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum l1tex__t_requests_pipe_lsu_mem_global_op_st.sum
lts__t_requests_op_red.sum lts__t_sectors_op_red.sum lts__t_sectors_op_read.sum lts__t_sectors_op_write.sum lts__t_sectors_op_atom.sum
lts__t_sector_hit_rate.pct lts__t_sector_op_red_hit_rate.pct lts__throughput.avg.pct_of_peak_sustained_elapsed
dram__bytes_op_read.sum dram__bytes_op_write.sum dram__throughput.avg.pct_of_peak_sustained_elapsed
smsp__warps_eligible.avg.per_cycle_active smsp__issue_active.avg.pct_of_peak_sustained_active sm__warps_active.avg.pct_of_peak_sustained_active"
Q=$(ncu --query-metrics 2>/dev/null | awk '{print $1}')
M=""; for m in $WANT; do b=${m%%.*}; if echo "$Q" | grep -qx "$b"; then M="$M,$m"; else echo "# metric not available: $m"; fi; done 2>/dev/null; M=${M#,}
for v in $3; do
  n=1; case $v in W0|W1|W2|W3s|W9q) n=8 ;; esac
  ncu -k regex:agg_ --launch-count $n --metrics $M,regex:"smsp__average_warps_issue_stalled_.*_per_issue_active\.ratio" \
      --csv --page raw ./sgm $DD/$S $v 1 > ncuA_${v}_$S.csv 2> ncuA_err.txt || { echo "ncu failed $v"; head -5 ncuA_err.txt; }
  python3 - ncuA_${v}_$S.csv $v $S <<'PY'
import csv, sys
L = open(sys.argv[1]).read().splitlines(); i = next(k for k, l in enumerate(L) if l.startswith('"ID"'))
R = list(csv.reader(L[i:])); h, u, rows = R[0], R[1], R[2:]
num = lambda r, k: float(r[h.index(k)].replace(',', ''))
tu = u[h.index('gpu__time_duration.sum')]; ts = {'ns': 1e-6, 'nsecond': 1e-6, 'us': 1e-3, 'usecond': 1e-3, 'ms': 1.0, 'msecond': 1.0}[tu]
w = [num(r, 'gpu__time_duration.sum') for r in rows]; W = sum(w)
out = [f"launches {len(rows)}", f"time_ms {W * ts:.3f}"]
stalls = []
for k, unit in zip(h, u):
    if "__" not in k or k == "gpu__time_duration.sum" or k.startswith(("device__", "c2clink__")): continue
    try: vals = [num(r, k) for r in rows]
    except ValueError: continue
    x = sum(vals) if k.endswith('.sum') else sum(a * b for a, b in zip(vals, w)) / W      # .sum: total, else time-weighted
    if k.startswith('smsp__average_warps_issue_stalled_'): stalls.append((x, k[34:].replace('_per_issue_active.ratio', ''))); continue
    out.append(f"{k} {x:.4g}{'' if unit in ('', '%') else ' ' + unit}")
print(f"NCUA {sys.argv[2]} {sys.argv[3]} " + " | ".join(out) + " | top stalls " + ", ".join(f"{n} {x:.2f}" for x, n in sorted(stalls, reverse=True)[:4]))
PY
done
