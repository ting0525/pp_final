#!/usr/bin/env python3
"""Paired table for the W9 batches: per job, every version's median (total, memset, agg, wta, e2e), then the median and
range over jobs of the absolute values and of within-job ratios.
usage: python w9table.py <log glob> <reference version for ratios> [second reference ...]"""
import glob, re, statistics, sys

def parse(p):
    out, cur = {}, None
    for line in open(p, encoding='utf-8'):
        m = re.match(r'### (\S+) (\S+)', line)
        if m: cur = m.groups(); continue
        m = re.match(r'gpu \S+\s+census ([\d.]+)\s+cost/memset ([\d.]+)\s+agg ([\d.]+)\s+wta\+lr ([\d.]+)\s+total ([\d.]+).*device ([\d.]+) GB', line)
        if m and cur: out.setdefault(cur, {}).update(zip(['census', 'memset', 'agg', 'wta', 'total', 'GB'], map(float, m.groups())))
        m = re.match(r'\s+e2e \S+ .*: ([\d.]+) ms', line)
        if m and cur: out[cur]['e2e'] = float(m.group(1))
    return out

files = sorted(glob.glob(sys.argv[1])); refs = sys.argv[2:]
jobs = [parse(p) for p in files]
keys = sorted(set().union(*jobs), key=lambda k: (k[0], k[1]))
med = lambda xs: statistics.median(xs)
rng = lambda xs: f"[{min(xs):.3f}, {max(xs):.3f}]"
print(f"files: {', '.join(files)}")
print("| 資料 | 版本 | 總時間 ms | 成本表＋S 清零區間 | 聚合 | WTA | 端對端 | 申請 GB | " + " | ".join(f"÷{r}（範圍）" for r in refs) + " |")
print("|---|---|---|---|---|---|---|---|" + "---|" * len(refs))
for s, v in keys:
    if not all((s, v) in j for j in jobs): continue
    col = lambda f: med([j[(s, v)][f] for j in jobs])
    rat = []
    for r in refs:
        if all((s, r) in j for j in jobs):
            xs = [j[(s, v)]['total'] / j[(s, r)]['total'] for j in jobs]; rat.append(f"{med(xs):.3f} {rng(xs)}")
        else: rat.append("—")
    print(f"| {s} | {v} | {col('total'):.3f} | {col('memset'):.3f} | {col('agg'):.3f} | {col('wta'):.3f} | {col('e2e'):.3f} | {col('GB'):.3f} | " + " | ".join(rat) + " |")
