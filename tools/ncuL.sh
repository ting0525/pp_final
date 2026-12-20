#!/bin/bash
# Codex REVIEW_IMPL P1-F / P2-G-3: global-load counts of the aggregation kernel (instructions, requests, sectors, L1 misses, L2 read/write),
# same frozen binary, W5 / W5v / W5v2. Unavailable metrics are dropped and listed.  usage: bash ncuL.sh <tag> <set> "<versions>"
cd ~/sgm/runs/$1 || exit 1; S=$2; DD=~/sgm/data; export PATH=/usr/local/cuda/bin:$PATH
WANT="gpu__time_duration.sum smsp__inst_executed.sum smsp__inst_executed_op_global_ld.sum l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum
lts__t_sectors_srcunit_tex_op_read.sum lts__t_sectors_srcunit_tex_op_write.sum lts__t_bytes.sum l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum"
Q=$(ncu --query-metrics 2>/dev/null | awk '{print $1}')
M=""; for m in $WANT; do b=${m%.sum}; if echo "$Q" | grep -qx "$b"; then M="$M,$m"; else echo "# metric not available: $m"; fi; done; M=${M#,}
for v in $3; do
  ncu -k regex:agg_ --launch-count 1 --metrics $M --csv --page raw ./sgm $DD/$S $v 1 > ncuL_${v}_$S.csv 2> ncuL_err.txt || { echo "ncu failed $v"; head -5 ncuL_err.txt; }
  python3 - ncuL_${v}_$S.csv $v $S <<'PY'
import csv, sys
L = open(sys.argv[1]).read().splitlines(); i = next(k for k, l in enumerate(L) if l.startswith('"ID"'))
R = list(csv.reader(L[i:])); h, u, r = R[0], R[1], R[2]
out = []
for k, unit in zip(h, u):
    if '__' not in k: continue
    x = float(r[h.index(k)].replace(',', ''))
    if k == 'gpu__time_duration.sum': x *= {'ns': 1e-6, 'nsecond': 1e-6, 'us': 1e-3, 'usecond': 1e-3, 'ms': 1.0, 'msecond': 1.0}[unit]; unit = 'ms'
    out.append(f"{k}={x:.6g}{'' if unit in ('', 'ms') and k != 'gpu__time_duration.sum' else ' ' + unit}")
print(f"NCUL {sys.argv[3]} {sys.argv[2]} " + '  '.join(out))
PY
done
