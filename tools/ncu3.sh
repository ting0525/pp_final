#!/bin/bash
# R5 counters (Codex P1-9): one metric set, same build, same sizes, for the aggregation kernel(s) of ONE pipeline run.
# usage (on gpu4): bash ncu3.sh <tag> <set> "<versions>" [kernel regex: agg_ (default) | wta_]  -> ncu3_<k>_<v>_<set>.csv + NCU lines
cd ~/sgm/runs/$1 || exit 1; S=$2; K=${4:-agg_}; DD=~/sgm/data; export PATH=/usr/local/cuda/bin:$PATH
M=gpu__time_duration.sum,smsp__inst_executed.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed
M=$M,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,l1tex__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active
M=$M,smsp__warps_eligible.avg.per_cycle_active,smsp__issue_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread
M=$M,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed
M=$M,launch__occupancy_limit_registers,sm__maximum_warps_per_active_cycle_pct
for v in $3; do
  n=1; [ "$K" = agg_ ] && case $v in W0|W1|W2|W3s) n=8 ;; esac     # aggregation launches per pipeline run (WTA: 1)
  ncu -k regex:"$K" --launch-count $n --metrics $M,regex:"smsp__average_warps_issue_stalled_.*_per_issue_active\.ratio" \
      --csv --page raw ./sgm $DD/$S $v 1 > ncu3_${K%_}_${v}_$S.csv 2> ncu3_err.txt || { echo "ncu failed $v"; head -5 ncu3_err.txt; }
  python3 - ncu3_${K%_}_${v}_$S.csv "$v $K" $S <<'PY'
import csv, sys
L = open(sys.argv[1]).read().splitlines(); i = next(k for k, l in enumerate(L) if l.startswith('"ID"'))
R = list(csv.reader(L[i:])); h, u, rows = R[0], R[1], R[2:]
def num(r, name):
    try: return float(r[h.index(name)].replace(',', ''))
    except Exception: return float('nan')
sumk = ['gpu__time_duration.sum', 'smsp__inst_executed.sum', 'dram__bytes_op_read.sum', 'dram__bytes_op_write.sum', 'lts__t_bytes.sum',
        'l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum', 'l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum']
tot = {k: sum(num(r, k) for r in rows) for k in sumk}
w = [num(r, 'gpu__time_duration.sum') for r in rows]; W = sum(w)
avg = lambda k: sum(num(r, k) * wi for r, wi in zip(rows, w)) / W     # time-weighted over the launches
units = dict(zip(h, u))
tscale = {'nsecond': 1e-6, 'ns': 1e-6, 'usecond': 1e-3, 'us': 1e-3, 'msecond': 1.0, 'ms': 1.0}[units['gpu__time_duration.sum']]  # unknown unit -> error (REVIEW_IMPL P1-E)
stalls = sorted(((avg(k), k.replace('smsp__average_warps_issue_stalled_', '').replace('_per_issue_active.ratio', '')) for k in h
                 if k.startswith('smsp__average_warps_issue_stalled_')), reverse=True)[:4]
print(f"NCU {sys.argv[2]} {sys.argv[3]} launches {len(rows)}  time {W * tscale:.3f} ms  warp-inst {tot['smsp__inst_executed.sum']:.4g}"
      f"  dram R {tot['dram__bytes_op_read.sum']:.4g} W {tot['dram__bytes_op_write.sum']:.4g} {units.get('dram__bytes_op_read.sum','')}  dram% {avg('dram__throughput.avg.pct_of_peak_sustained_elapsed'):.1f}"
      f"  L2 bytes {tot['lts__t_bytes.sum']:.4g}  L2 hit {avg('lts__t_sector_hit_rate.pct'):.1f}%  L1 hit {avg('l1tex__t_sector_hit_rate.pct'):.1f}%"
      f"  active warps {avg('sm__warps_active.avg.pct_of_peak_sustained_active'):.1f}%  eligible/cycle {avg('smsp__warps_eligible.avg.per_cycle_active'):.2f}"
      f"  issue active {avg('smsp__issue_active.avg.pct_of_peak_sustained_active'):.1f}%  regs {num(rows[0], 'launch__registers_per_thread'):.0f}"
      f"  local ld/st {tot['l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum']:.0f}/{tot['l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum']:.0f}"
      f"  SM% {avg('sm__throughput.avg.pct_of_peak_sustained_elapsed'):.1f}  top stalls " + ', '.join(f"{n} {x:.2f}" for x, n in stalls))
PY
done
