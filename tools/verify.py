#!/usr/bin/env python3
"""Batch acceptance for timing logs (Codex REVIEW_IMPL P1-B).
usage: python tools/verify.py <log> [<log> ...]
Each jobT log prints its planned order ("## <set> order: v1 v2 ..." or "## <name> order: set:v set:v ...").
A batch passes only if every planned item appears exactly once, nothing unplanned appears, every item has rc=0,
every W item says 'check: ALL MATCH' (3/3), and every item has exactly 20 total samples (and 20 e2e samples).
Exit 0 = all logs pass, 1 = any failure (each problem is printed)."""
import re, sys

def items_of(path):
    planned, blocks, cur = [], {}, None
    for line in open(path, encoding='utf-8', errors='replace'):
        line = line.rstrip('\n')
        m = re.match(r'## (\S+) order: (.*)$', line)
        if m and ':' not in m.group(2).split()[0]:
            planned += [(m.group(1), v) for v in m.group(2).split()]; continue
        m = re.match(r'## .*order: (.*)$', line)
        if m:
            planned += [tuple(it.split(':')) for it in m.group(1).split()]; continue
        m = re.match(r'### (\S+) (\S+)$', line)
        if m:
            cur = (m.group(1), m.group(2)); blocks.setdefault(cur, []).append([]); continue
        if cur: blocks[cur][-1].append(line)
    return planned, blocks

bad = 0
for p in sys.argv[1:]:
    planned, blocks = items_of(p); probs = []
    if not planned: probs.append('no planned order line')
    for k in planned:
        if k not in blocks: probs.append(f'{k} missing')
    for k, bl in blocks.items():
        if k not in planned: probs.append(f'{k} not planned')
        if len(bl) != 1: probs.append(f'{k} appears {len(bl)} times'); continue
        b = bl[0]; txt = '\n'.join(b)
        rc = [l for l in b if l.startswith('rc=')]
        if rc != ['rc=0']: probs.append(f'{k} rc lines {rc}')
        if k[1].startswith('W') and 'check: ALL MATCH reference disparities (3/3 files)' not in txt:
            probs.append(f'{k} no ALL MATCH')
        for tag in ('samples total ms:', 'samples e2e ms:'):
            s = [l for l in b if l.strip().startswith(tag)]
            if len(s) != 1 or len(s[0].split(':', 1)[1].split()) != 20: probs.append(f'{k} {tag} not 20 samples')
    n = len(planned); bad += bool(probs)
    print(f"{'FAIL' if probs else 'PASS'} {p}: {n} planned, {sum(len(v) for v in blocks.values())} blocks"
          + ''.join(f'\n    {x}' for x in probs[:20]))
sys.exit(1 if bad else 0)
