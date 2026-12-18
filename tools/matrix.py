#!/usr/bin/env python3
"""Build the correctness matrix (PASS / UNSUPPORTED / FAIL / not run) from jobC_*.log RESULT lines.
usage: python tools/matrix.py logs/r4_correctness > logs/r4_correctness/MATRIX.md"""
import sys, glob, re, os, collections
d = sys.argv[1]; res = collections.OrderedDict(); extra = []
for f in sorted(glob.glob(os.path.join(d, 'jobC_*.log'))):
    for line in open(f, encoding='utf-8', errors='replace'):
        m = re.match(r'RESULT (\S+) (\S+) (.*?) ?: (\S+)', line)
        if not m or m.group(1) == 'selftest': continue
        s, v, args, st = m.groups(); st = st.split('(')[0]
        if args.strip() and args.strip() != 'disp-only': extra.append((s, v, args.strip(), st)); continue
        res.setdefault(s, {})[v] = st + ('*' if args.strip() == 'disp-only' else '')
vers = []
for s in res:
    for v in res[s]:
        if v not in vers: vers.append(v)
sym = {'PASS': '✓', 'PASS*': '✓*', 'UNSUPPORTED': '不支援', 'UNSUPPORTED*': '不支援', 'FAIL': '✗', 'FAIL*': '✗'}
print('| 資料 | ' + ' | '.join(vers) + ' |'); print('|---' * (len(vers) + 1) + '|')
for s in res: print(f'| {s} | ' + ' | '.join(sym.get(res[s].get(v, ''), '—') for v in vers) + ' |')
c = collections.Counter(st.rstrip('*') for s in res for st in res[s].values()); c2 = collections.Counter(st for *_, st in extra)
print('\n✓ = 比對 8 張 L、census、三張視差圖（表版另比 C；W0/W1 的 L 由 S 逐方向快照相減得到，另比 S；cpu 比 C、S、census、三圖）。\n✓* = 只比三張視差圖（motofull 太大，標準答案只有 C++ 版的三圖）。moto128／moto144 的 L 只有 sha256。— = 沒跑。')
print(f'\n主矩陣：PASS {c["PASS"]}、不支援 {c["UNSUPPORTED"]}、FAIL {c["FAIL"]}、未跑（—）{sum(1 for s in res for v in vers if v not in res[s])}')
print(f'block／lanes 變化：PASS {c2["PASS"]}、不支援 {c2["UNSUPPORTED"]}、FAIL {c2["FAIL"]}')
for s, v, a, st in extra:
    if st != 'PASS': print(f'- {s} {v} {a}: {st}')
