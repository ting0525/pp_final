#!/usr/bin/env python3
"""--neg nozero check (REVIEW_FIXES2 P2-3).
usage: nozero_check.py <got S.u16> <reference S.u16> <reference sha256> <cells> <k>
       nozero_check.py --selftest <got> <ref> <sha256> <cells> <k>
The negative run starts S at 0x0101 in every u16 (cudaMemset(dS, 1, ...)) and never clears it, so after k pipeline runs
every cell must be exactly (0x0101 + k * S_ref) mod 2^16. With reps = 2 the binary runs the pipeline 5 + 2 times while
timing and 5 + 2 times end to end before --dump reads S, so k = 14 (largest value 257 + 14 * 1456 = 20641, no wrap).
Passes only if: the reference has exactly <cells> u16 and its full SHA-256 equals <reference sha256>; the result has
exactly <cells> u16; and every cell matches with the given k (no search over k, no truncation by zip).
--selftest runs the check on the real files and on four broken variants (truncated reference, wrong digest, k - 1,
one changed cell in the result); only the unbroken one may pass. Exit 0 = pass, 1 = fail, 2 = usage.
"""
import array, hashlib, sys

def check(got_b, ref_b, want_sha, cells, k):
    if len(ref_b) != 2 * cells: return f"reference has {len(ref_b)} bytes, want {2 * cells}"
    h = hashlib.sha256(ref_b).hexdigest()
    if len(want_sha) != 64 or h != want_sha: return f"reference sha256 {h[:12]} != listed {want_sha[:12]}"
    if len(got_b) != 2 * cells: return f"result has {len(got_b)} bytes, want {2 * cells}"
    r = array.array('H', ref_b); a = array.array('H', got_b)
    exp = array.array('H', [(257 + k * x) & 0xFFFF for x in r])
    if exp == a: return None
    i = next(i for i in range(cells) if exp[i] != a[i])
    return f"cell {i}: {a[i]} != 0x0101 + {k} x {r[i]}"

args = sys.argv[1:]; st = args[:1] == ['--selftest']
if st: args = args[1:]
if len(args) != 5: print(__doc__); sys.exit(2)
got_b = open(args[0], 'rb').read(); ref_b = open(args[1], 'rb').read(); sha = args[2]; cells = int(args[3]); k = int(args[4])
if not st:
    e = check(got_b, ref_b, sha, cells, k)
    print(f"ok (S = 0x0101 + {k} x reference in all {cells} cells, reference sha256 {sha[:12]})" if e is None else f"bad: {e}")
    sys.exit(0 if e is None else 1)
bad_sha = ('0' if sha[0] != '0' else '1') + sha[1:]
g2 = bytearray(got_b); g2[2 * (cells // 2)] ^= 1
cases = [('as given', got_b, ref_b, sha, k, True), ('truncated reference', got_b, ref_b[:-2], sha, k, False),
         ('wrong digest', got_b, ref_b, bad_sha, k, False), (f'k = {k - 1}', got_b, ref_b, sha, k - 1, False),
         ('one changed cell', bytes(g2), ref_b, sha, k, False)]
ok = 0
for name, g, r, s, kk, want in cases:
    e = check(g, r, s, cells, kk); passed = e is None
    print(f"  checker selftest {name}: {'pass' if passed else 'fail (' + e + ')'} -> {'as expected' if passed == want else 'WRONG'}")
    ok += passed == want
print(f"checker selftest: {ok} / {len(cases)} as expected")
sys.exit(0 if ok == len(cases) else 1)
