#!/usr/bin/env python3
"""Count instruction kinds per aggregation kernel in the gfx1201 assembly (hipcc --save-temps .s file)."""
import re, sys
from collections import Counter
txt = open(sys.argv[1]).read()
parts = re.split(r"\n(_Z\w+):[^\n]*\n", txt)
want = {"agg_h2_kernelILi32ELi1ELb1ELb0ELi1ELi0E": "W5 (32,1)", "agg_h2_kernelILi32ELi2ELb1ELb0ELi1ELi0E": "W5 (32,2)",
        "agg_h2_kernelILi32ELi2ELb1ELb0ELi1ELi2E": "W5v2 (32,2)", "agg_kernelILi32ELi1ELb1ELb0ELi1E": "W3 (32,1)",
        "agg_kernelILi32ELi2ELb1ELb0ELi1E": "W3 (32,2)", "agg_kernelILi32ELi2ELb1ELb0ELi2E": "W9 (32,2)", "agg_kernelILi32ELi2ELb1ELb0ELi3E": "W9w (32,2)"}
for n, b in zip(parts[1::2], parts[2::2]):
    for k, lab in want.items():
        if k not in n: continue
        ins = [l.split()[0] for l in b.split("\n.Lfunc_end")[0].splitlines() if l.startswith("\t") and not l.strip().startswith((".", ";"))]
        c = Counter(ins)
        pk = {i: x for i, x in c.items() if i.startswith("v_pk_")}
        ld = {i: x for i, x in c.items() if i.startswith("global_load")}
        at = {i: x for i, x in c.items() if "atomic" in i}
        xl = sum(x for i, x in c.items() if i.startswith(("ds_bpermute", "ds_swizzle", "v_permlane")) or "dpp" in i)
        print(f"{lab}: {len(ins)} instructions | packed {pk} | loads {ld} | atomics {at} | cross-lane {xl} | v_perm {c.get('v_perm_b32', 0)} | scratch {sum(x for i, x in c.items() if i.startswith('scratch_'))}")
