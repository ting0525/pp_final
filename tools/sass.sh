#!/bin/bash
# dump the SASS of chosen kernels from one binary (Codex P1-9: W3 / W4 / W5 from the same build and flags)
cd ~/sgm/runs/$1 || exit 1; export PATH=/usr/local/cuda/bin:$PATH
cuobjdump -sass sgm > all.sass
for k in "W3 _Z10agg_kernelILi32ELi1ELb1ELb0ELi1EEv7AggArgs" "W4 _Z10agg_kernelILi32ELi1ELb1ELb1ELi1EEv7AggArgs" "W5 _Z13agg_h2_kernelILi32ELi1ELb1ELb0EEv7AggArgs"; do
  set -- $k
  awk -v f="$2" '/Function : /{p=($3==f)} p' all.sass > sass_$1_D128.txt
  # instructions, and the instructions inside the hottest loop (between the last backward branch target and that branch)
  python3 - sass_$1_D128.txt $1 <<'PY'
import re, sys
ins = [(int(m.group(1), 16), m.group(2).strip()) for m in (re.match(r'\s+/\*([0-9a-f]{4})\*/\s+(.*?);', l) for l in open(sys.argv[1])) if m]
loops = []
for a, t in ins:
    m = re.search(r"BRA\s+(?:!?U?P\d,\s*)?0x([0-9a-f]+)", t)
    if m and int(m.group(1), 16) < a and "EXIT" not in t: loops.append((int(m.group(1), 16), a))
big = max(loops, key=lambda p: p[1] - p[0]) if loops else None
body = [t for a, t in ins if big and big[0] <= a <= big[1]]
ops = {}
for t in body:
    op = re.sub(r'^@!?U?P\w+\s+', '', t).split()[0]; ops[op] = ops.get(op, 0) + 1
print(f"SASS {sys.argv[2]}: {len(ins)} instructions; largest backward-branch loop 0x{big[0]:04x}-0x{big[1]:04x}: {len(body)} instructions" if big else f"SASS {sys.argv[2]}: no loop found")
print("  top opcodes in loop:", ', '.join(f"{k} {v}" for k, v in sorted(ops.items(), key=lambda x: -x[1])[:14]))
PY
done
rm all.sass
