#!/usr/bin/env python3
"""Per-step paired ratios (T_new / T_old, within job, median [min, max] over jobs) on two platforms side by side."""
import glob, re, statistics, sys
def parse(p):
    out, cur = {}, None
    for l in open(p, encoding='utf-8'):
        m = re.match(r'### (\S+) (\S+)', l)
        if m: cur = m.groups(); continue
        m = re.match(r'gpu \S+.*total ([\d.]+)', l)
        if m and cur: out[cur] = float(m.group(1))
    return out
def jobs(*pats): return [parse(p) for pat in pats for p in sorted(glob.glob(pat))]
NV = {'main': jobs('logs/freeze/jobT_main_4*.log'), 'w9': jobs('logs/next/w9w/jobT_w9_6*.log')}
AMD = {'a': jobs('logs/next/amd/jobT_amd_a_7*.log'), 'b': jobs('logs/next/amd/jobT_amd_b_7*.log')}
def ratio(js, s, new, old):
    xs = [j[(s, new)] / j[(s, old)] for j in js if (s, new) in j and (s, old) in j]
    return f"{statistics.median(xs):.3f} [{min(xs):.3f}, {max(xs):.3f}]" if len(xs) == 3 else "—"
def pick(plat, s, new, old):
    for js in plat.values():
        r = ratio(js, s, new, old)
        if r != "—": return r
    return "—"
steps = [('W1', 'W0', '成本當場算'), ('W2', 'W1', '每方向寫 L（8 B）'), ('W3', 'W2', '8 方向一次啟動'), ('W3s', 'W3', '（對照）8 條 stream'),
         ('W5', 'W3', 'half2 kernel'), ('W5v2', 'W5', '16-byte 向量讀取'), ('W9', 'W1', '（2 B）原子 S 並行'), ('W9w', 'W9', '（2 B）64-bit 原子'),
         ('W5v2', 'W0', '整條主線 W0→W5v2')]
print("| 步驟 | 改了什麼 | " + " | ".join(f"NVIDIA {s}" for s in ['cones', 'moto128', 'motofull']) + " | " + " | ".join(f"AMD {s}" for s in ['cones', 'moto128', 'motofull']) + " |")
print("|---|---|" + "---|" * 6)
for new, old, what in steps:
    print(f"| {old}→{new} | {what} | " + " | ".join(pick(NV, s, new, old) for s in ['cones', 'moto128', 'motofull']) + " | "
          + " | ".join(pick(AMD, s, new, old) for s in ['cones', 'moto128', 'motofull']) + " |")
