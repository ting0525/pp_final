#!/usr/bin/env python3
"""Table of the W9 counters from ncuA_<v>_<set>.csv (sum over the launches of one pipeline run; ratios time-weighted)."""
import csv, glob, os, sys
K = [('time ms', 'gpu__time_duration.sum', 't'), ('warp 指令 G', 'smsp__inst_executed.sum', 1e-9),
     ('RED 指令 M', 'smsp__inst_executed_op_global_red.sum', 1e-6), ('LD 指令 M', 'smsp__inst_executed_op_global_ld.sum', 1e-6),
     ('ST 指令 M', 'smsp__inst_executed_op_global_st.sum', 1e-6),
     ('L1 RED sector M', 'l1tex__t_sectors_pipe_lsu_mem_global_op_red.sum', 1e-6), ('L2 RED request M', 'lts__t_requests_op_red.sum', 1e-6),
     ('L2 RED sector M', 'lts__t_sectors_op_red.sum', 1e-6), ('L2 讀 sector M', 'lts__t_sectors_op_read.sum', 1e-6), ('L2 寫 sector M', 'lts__t_sectors_op_write.sum', 1e-6),
     ('L2 命中 %', 'lts__t_sector_hit_rate.pct', 'avg'), ('L2 RED 命中 %', 'lts__t_sector_op_red_hit_rate.pct', 'avg'),
     ('DRAM 讀 GB', 'dram__bytes_op_read.sum', 1e-9), ('DRAM 寫 GB', 'dram__bytes_op_write.sum', 1e-9),
     ('DRAM %', 'dram__throughput.avg.pct_of_peak_sustained_elapsed', 'avg'), ('L2 %', 'lts__throughput.avg.pct_of_peak_sustained_elapsed', 'avg'),
     ('eligible/cycle', 'smsp__warps_eligible.avg.per_cycle_active', 'avg'), ('issue %', 'smsp__issue_active.avg.pct_of_peak_sustained_active', 'avg')]
def load(p):
    L = open(p).read().splitlines(); i = next(k for k, l in enumerate(L) if l.startswith('"ID"'))
    R = list(csv.reader(L[i:])); h, u, rows = R[0], R[1], R[2:]
    num = lambda r, k: float(r[h.index(k)].replace(',', ''))
    w = [num(r, 'gpu__time_duration.sum') for r in rows]; W = sum(w)
    ts = {'ns': 1e-6, 'nsecond': 1e-6, 'us': 1e-3, 'usecond': 1e-3, 'ms': 1.0, 'msecond': 1.0}[u[h.index('gpu__time_duration.sum')]]
    out = {}
    for name, k, sc in K:
        if k not in h: out[name] = None; continue
        if sc == 't': out[name] = W * ts
        elif sc == 'avg': out[name] = sum(num(r, k) * x for r, x in zip(rows, w)) / W
        else:
            unit = u[h.index(k)]; f = {'byte': 1, 'Kbyte': 1e3, 'Mbyte': 1e6, 'Gbyte': 1e9}.get(unit, 1)
            out[name] = sum(num(r, k) for r in rows) * f * sc
    st = sorted(((sum(num(r, k) * x for r, x in zip(rows, w)) / W, k[34:].replace('_per_issue_active.ratio', '')) for k in h
                 if k.startswith('smsp__average_warps_issue_stalled_') and k.endswith('.ratio')), reverse=True)[:3]
    out['top stalls'] = ', '.join(f"{n} {x:.1f}" for x, n in st); out['launches'] = len(rows)
    return out
d = sys.argv[1]
for s in ['moto128', 'motofull']:
    vs = ['W1', 'W9q', 'W9', 'W9w']; T = {v: load(os.path.join(d, f'ncuA_{v}_{s}.csv')) for v in vs}
    print(f"\n### {s}（一次管線的聚合 kernel 加總；W1、W9q 8 次啟動，W9、W9w 1 次）\n")
    print("| 指標 | " + " | ".join(vs) + " |"); print("|---|" + "---|" * len(vs))
    for name, _, _ in K + [('top stalls', 0, 0)]:
        print(f"| {name} | " + " | ".join('—' if T[v][name] is None else (T[v][name] if isinstance(T[v][name], str) else f"{T[v][name]:.4g}") for v in vs) + " |")
