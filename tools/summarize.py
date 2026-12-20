#!/usr/bin/env python3
"""Summarize R5 timing logs (jobT_*.log) into markdown tables.
Per job: the median of 20 runs (upper median, 11th of 20). Across the 3 independent jobs: median and range of those.
Ratios (x / W5) are formed inside each job first, then summarized (Codex P1-15 item 4).
usage: python tools/summarize.py logs/r5 > logs/r5/SUMMARY.md"""
import sys, re, os, glob, statistics as st
d = sys.argv[1]

def parse(path):
    out, cur = {}, None
    for line in open(path, encoding='utf-8', errors='replace'):
        m = re.match(r'### (\S+) (?:cpu threads (\d+)|(\S+))', line)
        if m:
            s, t, v = m.groups(); cur = (s, f'cpu{t}' if t else v); out[cur] = {}; continue
        if cur is None: continue
        r = out[cur]
        m = re.match(r'gpu \S+\s+census ([\d.]+)\s+cost/memset ([\d.]+)\s+agg ([\d.]+)\s+wta\+lr ([\d.]+)\s+total ([\d.]+)', line)
        if m: r.update(zip(('census', 'cost', 'agg', 'wta', 'total'), map(float, m.groups())))
        m = re.search(r'e2e \S+\s+pinned.*?: ([\d.]+) ms', line)
        if m: r['e2e'] = float(m.group(1))
        m = re.search(r'requested ([\d.]+) GB .*warm-up ([\d.]+) GB', line)
        if m: r['req'], r['meminfo'] = map(float, m.groups())
        m = re.match(r'libSGM \S+ census\s+total ([\d.]+) ms.*e2e ([\d.]+) ms', line)
        if m: r['total'], r['e2e'] = map(float, m.groups())
        m = re.search(r'after first execute ([\d.]+).*libSGM own = ([\d.]+)', line)
        if m: r['meminfo'], r['own'] = map(float, m.groups())
        m = re.search(r'kept ([\d.]+)%, bad among kept ([\d.]+)%', line)
        if m: r['kept'], r['badk'] = map(float, m.groups())
        m = re.match(r'cpu threads (\d+)\s+census ([\d.]+)\s+cost ([\d.]+)\s+agg ([\d.]+)\s+wta\+lr ([\d.]+)\s+total ([\d.]+) ms\s+\((\w+)', line)
        if m:
            r['cold' if m.group(7) == 'cold' else 'cpu_warm'] = float(m.group(6))
        m = re.match(r'cpu threads \d+ .*total ([\d.]+) ms \(min ([\d.]+) max ([\d.]+), n=(\d+), warm\)', line)
        if m: r['cpu_warm'], r['cpu_n'] = float(m.group(1)), int(m.group(4))
        m = re.match(r'rc=(\d+)', line)
        if m: r['rc'] = int(m.group(1))
        if 'MISMATCH' in line: r['mismatch'] = True
    return out

def jobs(part):
    return [parse(p) for p in sorted(glob.glob(os.path.join(d, f'jobT_{part}_[0-9]*.log')))]

def agg3(vals):
    vals = [v for v in vals if v is not None]
    if not vals: return '—'
    if len(vals) == 1: return f'{vals[0]:.3f}'
    return f'{st.median(vals):.3f}（{min(vals):.3f}～{max(vals):.3f}）'

def fmt_ratio(vals):
    vals = [v for v in vals if v is not None]
    if not vals: return '—'
    return f'{st.median(vals):.2f}×（{min(vals):.2f}～{max(vals):.2f}）' if len(vals) > 1 else f'{vals[0]:.2f}×'

M = jobs('main')
print(f'# 量測摘要 {os.path.basename(os.path.normpath(d))}（{len(M)} 個獨立 job；每格 = 各 job 的 20 次中位數，再取 job 間中位數（範圍））\n')
bad = [(k, j) for j, J in enumerate(M) for k, r in J.items() if r.get('rc', 0) != 0 or r.get('mismatch')]
print('註：記憶體與品質欄取第 1 個 job（3 個 job 的值相同）；吞吐量由四捨五入到 0.001 ms 的聚合時間再算，畫圖時改用原始行的 Gcell-upd/s；main 每個 job 內三個尺寸用同一個打亂順序，每個版本連跑 20 次，不逐次交錯；範圍是 3 個觀測值，不是信賴區間。\n')
print('結束代碼非 0 或比對不符：' + ('無' if not bad else ', '.join(f'{k} job{j + 1}' for k, j in bad)) + '\n')
NAMES = ['W0', 'W1', 'W2', 'W3', 'W3s', 'W4', 'W0t', 'W4t', 'W5', 'W6', 'W5t', 'W6t', 'W7', 'W5v', 'W5v2', 'lib', 'libsym']
for s in ('cones', 'moto128', 'motofull'):
    print(f'## {s}\n')
    print('| 版本 | 總時間 ms | ÷W5（同 job 內） | 聚合 ms | WTA+LR ms | 端對端 ms | 申請記憶體 GB | MemGetInfo GB |')
    print('|---|---|---|---|---|---|---|---|')
    for v in NAMES:
        rs = [J.get((s, v), {}) for J in M]
        if not any(rs): continue
        ratio = [r.get('total') / J[(s, 'W5')]['total'] if r.get('total') and (s, 'W5') in J else None for r, J in zip(rs, M)]
        g = lambda k: agg3([r.get(k) for r in rs])
        name = {'lib': 'libSGM plain', 'libsym': 'libSGM 對稱'}.get(v, v)
        req = rs[0].get('req'); mi = rs[0].get('meminfo'); own = rs[0].get('own')
        memtxt = f'{mi:.3f}' + (f'（自身 {own:.3f}）' if own is not None else '') if mi is not None else '—'
        print(f'| {name} | {g("total")} | {fmt_ratio(ratio)} | {g("agg")} | {g("wta")} | {g("e2e")} | {req if req is not None else "—"} | {memtxt} |')
    q = [J.get((s, v), {}) for J in M for v in ('W5', 'lib', 'libsym')]
    print()
    for v, lab in (('W5', 'W 系列（全部版本答案相同）'), ('lib', 'libSGM plain'), ('libsym', 'libSGM 對稱')):
        r = M[0].get((s, v), {})
        if 'kept' in r: print(f'- 品質 {lab}：保留 {r["kept"]}%，保留中錯 {r["badk"]}%')
    print()

S = jobs('sweep')
if S:
    print('## 規模掃描（W5、W6、W5v2、libSGM plain；每秒更新格數 = 8·W·H·D ÷ 聚合時間；總吞吐 = W·H·D ÷ 總時間）\n')
    print('| 資料 | W×H×D | 格數（百萬） | W5 總 ms | W5 聚合 Gcell-upd/s | W5 端對端 ms | W6 總 ms | W5v2 總 ms | W5v2 聚合 Gcell-upd/s | libSGM 總 ms | W5÷libSGM（同 job） | W5v2÷libSGM（同 job） |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    sets = []
    for J in S:
        for (s, v) in J:
            if s not in sets: sets.append(s)
    def dims(s):
        p = os.path.join(d, '..', '..', 'data', s, 'meta.txt')
        try: W, H, D = map(int, open(p).read().split()[:3]); return W, H, D
        except Exception: return None
    for s in sorted(sets, key=lambda s: (dims(s) or (0, 0, 0))[2] * 10**8 + (dims(s) or (0, 0, 0))[0] * (dims(s) or (0, 0, 0))[1]):
        dm = dims(s); cells = dm[0] * dm[1] * dm[2] if dm else None
        rs5 = [J.get((s, 'W5'), {}) for J in S]; rs6 = [J.get((s, 'W6'), {}) for J in S]; rl = [J.get((s, 'lib'), {}) for J in S]; rv = [J.get((s, 'W5v2'), {}) for J in S]
        thr = [8 * cells / (r['agg'] * 1e-3) / 1e9 for r in rs5 if r.get('agg')] if cells else []
        ratio = [a.get('total') / b.get('total') if a.get('total') and b.get('total') else None for a, b in zip(rs5, rl)]
        ratio2 = [a.get('total') / b.get('total') if a.get('total') and b.get('total') else None for a, b in zip(rv, rl)]
        thr2 = [8 * cells / (r['agg'] * 1e-3) / 1e9 for r in rv if r.get('agg')] if cells else []
        print(f'| {s} | {"×".join(map(str, dm)) if dm else "?"} | {cells / 1e6:.1f} | {agg3([r.get("total") for r in rs5])} | '
              f'{st.median(thr):.0f} | {agg3([r.get("e2e") for r in rs5])} | {agg3([r.get("total") for r in rs6])} | '
              f'{agg3([r.get("total") for r in rv])} | {st.median(thr2) if thr2 else float("nan"):.0f} | '
              f'{agg3([r.get("total") for r in rl])} | {fmt_ratio(ratio)} | {fmt_ratio(ratio2)} |')
    print()

C = {}
for p in sorted(glob.glob(os.path.join(d, 'jobT_cpu[0-9].log'))): C.update(parse(p))
if C:
    print('## CPU 參考實作（gpu4，AMD EPYC 9654；QoS 每個 job 最多 2 顆 CPU；簡單 C++ 參考版，不是最佳 CPU）\n')
    print('| 資料 | 執行緒 | 冷啟動 ms | 暖機後 ms（n） | ÷ W5v2 總時間 | ÷ W5v2 端對端 |')
    print('|---|---|---|---|---|---|')
    gpu = {}
    for J in M + S:   # REVIEW_IMPL P1-D: a set measured in main uses only main; sweep is used only for sets main does not have
        for (s, v), r in J.items():
            if v == 'W5v2' and r.get('total') and not (J in S and any((s, 'W5v2') in K for K in M)):
                gpu.setdefault(s, []).append((r['total'], r.get('e2e')))
    for (s, v), r in C.items():
        g = gpu.get(s); w = r.get('cpu_warm')
        sp = f'{w / st.median(t for t, _ in g):,.0f}×' if g and w else '—'
        sp2 = f'{w / st.median(e for _, e in g if e):,.0f}×' if g and w else '—'
        print(f'| {s} | {v[3:]} | {r.get("cold", float("nan")):,.1f} | {w:,.1f}（{r.get("cpu_n", "?")}） | {sp} | {sp2} |' if w else f'| {s} | {v[3:]} | {r.get("cold", float("nan")):,.1f} | — | — | — |')
