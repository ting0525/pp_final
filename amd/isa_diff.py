#!/usr/bin/env python3
"""Compare kernels' gfx1201 assembly (hipcc --save-temps .s) with the branch structure kept (REVIEW_RESULTS P2-6, REVIEW_FIXES P2-6).
Body: every non-comment line between the kernel label and its own .Lfunc_endN label (instructions, labels, directives),
      with each .LBB label renamed to its order of first appearance inside the function, so two bodies match only if their
      instructions, operands and branch targets match.
Metadata: the kernel's single .amdhsa_kernel ... .end_amdhsa_kernel block (registers, scratch, LDS, ...). Only one rewrite
      is made: on the line whose directive is exactly .amdhsa_inst_pref_size, the pair ".Lfunc_end<own N>-<own symbol>" with
      the whole symbol (word boundaries on both sides) becomes "END-SELF" (N only numbers the function inside the file).
      Any other .Lfunc_end reference left in the metadata is an error.
Errors (exit 2): a kernel without exactly one metadata block, an empty or comment-only metadata block, a body without
      instructions (labels and directives only), a duplicated symbol, an unrecognised kernel layout. Differences: exit 1.
usage: isa_diff.py a.s mangled_a [b.s] mangled_b                 (one file: two kernels; two files: the same or two kernels)
       isa_diff.py --all a.s b.s [--allow-new name,name,...]    (every kernel; kernels only in b must be listed, none may vanish)"""
import hashlib, re, sys

def die(msg): print("ERROR " + msg); sys.exit(2)

def kernels(path):
    txt = open(path).read()
    lines = txt.split("\n")
    meta = {}
    for m in re.finditer(r"^[ \t]*\.amdhsa_kernel[ \t]+(\S+)[ \t]*\n(.*?)^[ \t]*\.end_amdhsa_kernel", txt, re.S | re.M):
        if m.group(1) in meta: die(f"{path}: two metadata blocks for {m.group(1)}")
        meta[m.group(1)] = [l.split(";")[0].strip() for l in m.group(2).splitlines() if l.split(";")[0].strip()]
        if not meta[m.group(1)]: die(f"{path}: empty metadata block (no directives) for {m.group(1)}")
    out, ends = {}, {}
    starts = [i for i, l in enumerate(lines) if re.match(r"^(_Z\w+):", l)]
    for i in starts:
        name = re.match(r"^(_Z\w+):", lines[i]).group(1)
        if name in out: die(f"{path}: symbol {name} defined twice")
        body, j = [], i + 1
        while j < len(lines) and not re.match(r"^\.Lfunc_end(\d+):", lines[j]):
            if re.match(r"^_Z\w+:", lines[j]): die(f"{path}: {name} has no .Lfunc_end before the next kernel")
            body.append(lines[j]); j += 1
        if j == len(lines): die(f"{path}: {name} has no .Lfunc_end label")
        ends[name] = re.match(r"^\.Lfunc_end(\d+):", lines[j]).group(1)
        labels, ins, n_ins = {}, [], 0
        for line in body:
            code = line.split(";")[0].rstrip()
            if not code.strip(): continue
            for lab in re.findall(r"\.LBB\d+_\d+", code):
                labels.setdefault(lab, f"L{len(labels)}")
            code = re.sub(r"\.LBB\d+_\d+", lambda m: labels[m.group(0)], code).strip()
            if not code.endswith(":") and not code.startswith("."): n_ins += 1
            ins.append(code)
        if n_ins == 0: die(f"{path}: no instructions in {name}")
        out[name] = ins
    for name in out:
        if name not in meta: die(f"{path}: no metadata block for kernel {name}")
        # REVIEW_FIXES2 P2-5: whole directive name, and the whole own symbol (not a prefix of a longer one, e.g. _Z1a in _Z1aX)
        own = re.compile(rf"(?<![\w.$])\.Lfunc_end{ends[name]}-{re.escape(name)}(?![\w.$])")
        fixed = []
        for l in meta[name]:
            if l.split()[0] == ".amdhsa_inst_pref_size": l = own.sub("END-SELF", l)
            if ".Lfunc_end" in l: die(f"{path}: {name} metadata refers to another function end: {l}")
            fixed.append(l)
        meta[name] = fixed
    for name in meta:
        if name not in out: die(f"{path}: metadata block without a kernel body: {name}")
    return out, meta

def h(x): return hashlib.sha256("\n".join(x).encode()).hexdigest()

def compare(A, ka, B, kb):
    for X, k in ((A, ka), (B, kb)):
        if k not in X[0]: die(f"kernel {k} not found")
    a, b = A[0][ka], B[0][kb]; ma, mb = A[1][ka], B[1][kb]
    same = a == b and ma == mb
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    print(f"{'IDENTICAL' if same else 'DIFFERENT'}  {ka} [{len(a)} lines, body {h(a)[:12]}, meta {h(ma)[:12]}]  vs  {kb} [{len(b)} lines, body {h(b)[:12]}, meta {h(mb)[:12]}]"
          + ("" if same else f"  body {'same' if a == b else 'differs from line ' + str(first + 1)}; metadata {'same' if ma == mb else 'differs'}"))
    return same

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--all":
        allow = set(args[args.index("--allow-new") + 1].split(",")) if "--allow-new" in args else set()
        A, B = kernels(args[1]), kernels(args[2])
        common = sorted(set(A[0]) & set(B[0])); gone = sorted(set(A[0]) - set(B[0])); new = sorted(set(B[0]) - set(A[0]))
        if not common: die("no common kernels")
        n = sum(compare(A, k, B, k) for k in common)
        print(f"common kernels: {n} IDENTICAL, {len(common) - n} DIFFERENT; only in first: {gone}; only in second: {new}")
        ok = n == len(common) and not gone and set(new) <= allow
        if set(new) - allow: print(f"not allowed new kernels: {sorted(set(new) - allow)}")
        sys.exit(0 if ok else 1)
    if len(args) == 3: A = kernels(args[0]); sys.exit(0 if compare(A, args[1], A, args[2]) else 1)
    if len(args) == 4: sys.exit(0 if compare(kernels(args[0]), args[1], kernels(args[2]), args[3]) else 1)
    print(__doc__); sys.exit(2)
