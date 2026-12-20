#!/usr/bin/env python3
"""Compare the SASS of every kernel present in two binaries (cuobjdump -sass), function by function.
usage (on gpu4): python3 sassdiff.py old_binary new_binary
Prints both binaries' sha256, the cuobjdump version and target arch, then per common kernel IDENTICAL / DIFFERENT with
line count and a hash of the normalised body (hex address comments removed; instructions and operands kept), and the kernels
only in one binary. A duplicated symbol (several code objects), an empty body or a body without any addressed
instruction line is an error (REVIEW_RESULTS P2-2, REVIEW_FIXES2 P2-6).
This supports "these kernels compile to the same instructions"; it says nothing about host code or run-time conditions."""
import hashlib, re, subprocess, sys

def funcs(b):
    out = subprocess.run(['cuobjdump', '-sass', b], capture_output=True, text=True, check=True).stdout
    archs = sorted(set(re.findall(r'arch = (\w+)', out)))
    fs, name, buf, raw = {}, None, [], []
    def close():
        if name is None: return
        if name in fs: sys.exit(f"{b}: kernel {name} appears more than once")
        if not buf: sys.exit(f"{b}: empty body for {name}")
        # REVIEW_FIXES2 P2-6: a body must hold real instructions (an address comment /*0010*/ followed by an opcode), not only stray lines
        if not any(re.search(r'/\*[0-9a-f]{4,}\*/\s+\S', l) for l in raw): sys.exit(f"{b}: no instructions in {name}")
        fs[name] = buf
    for line in out.splitlines():
        m = re.match(r'\s*Function : (\S+)', line)
        if m: close(); name, buf, raw = m.group(1), [], []
        elif name is not None:
            if line.strip().startswith('.') or 'Fatbin' in line or 'code for' in line or not line.strip(): continue
            raw.append(line); buf.append(re.sub(r'/\*[0-9a-f]{4,}\*/', '', line).strip())
    close()
    return fs, archs

sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()[:12]
hb = lambda x: hashlib.sha256('\n'.join(x).encode()).hexdigest()[:12]
ver = subprocess.run(['cuobjdump', '--version'], capture_output=True, text=True).stdout.strip().splitlines()[-1]
(a, aa), (b, ab) = funcs(sys.argv[1]), funcs(sys.argv[2])
print(f"old {sys.argv[1]} sha256 {sha(sys.argv[1])} arch {aa}; new {sys.argv[2]} sha256 {sha(sys.argv[2])} arch {ab}; {ver}")
same = diff = 0
for k in sorted(set(a) & set(b)):
    ok = a[k] == b[k]; same += ok; diff += not ok
    print(f"{'IDENTICAL' if ok else 'DIFFERENT'} {k} {len(a[k])} lines {hb(a[k])}" + ("" if ok else f" vs {len(b[k])} lines {hb(b[k])}"))
print(f"common kernels: {same} IDENTICAL, {diff} DIFFERENT")
for k in sorted(set(b) - set(a)): print(f"only in new: {k} ({len(b[k])} lines {hb(b[k])})")
for k in sorted(set(a) - set(b)): print(f"only in old: {k}")
# REVIEW_FIXES P2-2: the comparison above uses the full normalised text (hashes are only printed); the exit code says whether
# the expected result holds: same arch (sm_120), at least one common kernel, none different, none of the old ones missing
ok = aa == ab == ['sm_120'] and same > 0 and diff == 0 and not (set(a) - set(b))
print("RESULT " + ("OK" if ok else "NOT OK") + f" (arch {aa}/{ab}, {same} identical, {diff} different, {len(set(a) - set(b))} missing)")
sys.exit(0 if ok else 1)
