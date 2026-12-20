#!/usr/bin/env python3
"""Mutation test for isa_diff.py (REVIEW_FIXES P2-6): each edited copy of a real .s must give the expected verdict.
usage: isa_diff_selftest.py file.s kernel_symbol
  same      : every .LBB label of the file renumbered (and the function index shifted)   -> IDENTICAL (exit 0)
  branch    : one branch target changed to another existing label                      -> DIFFERENT (exit 1)
  resource  : .amdhsa_next_free_vgpr + 1                                                -> DIFFERENT (exit 1)
  end       : inst_pref_size refers to another function's end                           -> ERROR (exit 2)
  nometa    : the kernel's metadata block removed                                       -> ERROR (exit 2)
  dupmeta   : the kernel's metadata block duplicated                                    -> ERROR (exit 2)
  instr     : one instruction operand changed                                           -> DIFFERENT (exit 1)
  error cases must also print the expected diagnosis. Synthetic files (REVIEW_FIXES2 P2-5): own symbols that are prefixes of
  the referenced ones (_Z1a in _Z1aX) -> ERROR; empty / comment-only metadata on both sides -> ERROR; a body with labels and
  directives only -> ERROR; an indented instruction with another value -> DIFFERENT; --all with no common kernel -> ERROR,
  a vanished kernel -> DIFFERENT, a new kernel not allowed -> DIFFERENT, allowed -> IDENTICAL."""
import os, re, subprocess, sys, tempfile
src, k = sys.argv[1], sys.argv[2]
txt = open(src).read()
here = os.path.dirname(os.path.abspath(__file__))
m = re.search(rf"^{k}:[^\n]*\n(.*?)^\.Lfunc_end(\d+):", txt, re.S | re.M); body, endn = m.group(1), m.group(2)
mm = re.search(rf"^[ \t]*\.amdhsa_kernel[ \t]+{k}[ \t]*\n.*?^[ \t]*\.end_amdhsa_kernel[^\n]*\n", txt, re.S | re.M); meta = mm.group(0)

def renumber(t):
    seen = {}
    t = re.sub(r"\.LBB(\d+)_(\d+)", lambda x: seen.setdefault(x.group(0), f".LBB{int(x.group(1)) + 1000}_{len(seen) + 7}"), t)
    return re.sub(r"\.Lfunc_end(\d+)", lambda x: f".Lfunc_end{int(x.group(1)) + 1000}", t)

def branch(t):
    labs = sorted(set(re.findall(r"\.LBB\d+_\d+", body)))
    jumps = re.findall(r"(s_cbranch_\w+|s_branch)\s+(\.LBB\d+_\d+)", body)
    if len(labs) < 2 or not jumps: return None
    op, tgt = jumps[0]; other = next(l for l in labs if l != tgt)
    nb = body.replace(f"{op} {tgt}", f"{op} {other}", 1)
    return t.replace(body, nb, 1)

def resource(t):
    nm = re.sub(r"(\.amdhsa_next_free_vgpr\s+)(\d+)", lambda x: x.group(1) + str(int(x.group(2)) + 1), meta, count=1)
    return t.replace(meta, nm, 1) if nm != meta else None

def instr(t):
    nb = re.sub(r"(v_\w+\s+v)(\d+)", lambda x: x.group(1) + str(int(x.group(2)) + 1), body, count=1)
    return t.replace(body, nb, 1) if nb != body else None

cases = {
    "same": (renumber(txt), 0),
    "branch": (branch(txt), 1),
    "resource": (resource(txt), 1),
    "instr": (instr(txt), 1),
    "end": (txt.replace(meta, meta.replace(f".Lfunc_end{endn}-{k}", f".Lfunc_end{int(endn) + 1}-{k}"), 1), 2),
    "nometa": (txt.replace(meta, "", 1), 2),
    "dupmeta": (txt.replace(meta, meta + meta, 1), 2),
}

# REVIEW_FIXES2 P2-5: small synthetic files for parser corner cases (each error case must also give the expected diagnosis)
def synth(a_ref="_Z1a", b_ref="_Z1b", b_val="1", meta_a=None, meta_b=None, body_b=None):
    ka = "  .amdhsa_next_free_vgpr 4\n  .amdhsa_inst_pref_size ((.Lfunc_end7-%s)+63)/64\n" % a_ref
    kb = "  .amdhsa_next_free_vgpr 4\n  .amdhsa_inst_pref_size ((.Lfunc_end8-%s)+63)/64\n" % b_ref
    bb = body_b if body_b is not None else "    s_mov_b32 s0, %s\n    s_endpgm\n" % b_val
    return ("_Z1a:\n    s_mov_b32 s0, 1\n    s_endpgm\n.Lfunc_end7:\n_Z1b:\n" + bb + ".Lfunc_end8:\n"
            ".amdhsa_kernel _Z1a\n" + (ka if meta_a is None else meta_a) + ".end_amdhsa_kernel\n"
            ".amdhsa_kernel _Z1b\n" + (kb if meta_b is None else meta_b) + ".end_amdhsa_kernel\n")
other = "_Z9otherv:\n    s_endpgm\n.Lfunc_end0:\n.amdhsa_kernel _Z9otherv\n  .amdhsa_next_free_vgpr 1\n.end_amdhsa_kernel\n"
syn_cases = {   # name: (file text, arguments after the file, wanted exit, wanted text in the output)
    "syn_same": (synth(), ["_Z1a", "_Z1b"], 0, "IDENTICAL"),
    "syn_longer_symbol": (synth("_Z1aX", "_Z1bX"), ["_Z1a", "_Z1b"], 2, "refers to another function end"),
    "syn_empty_meta": (synth(meta_a="  ; only a comment\n", meta_b="\n"), ["_Z1a", "_Z1b"], 2, "empty metadata block"),
    "syn_labels_only": (synth(body_b=".LBB1_0:\n    .p2align 2\n"), ["_Z1a", "_Z1b"], 2, "no instructions in _Z1b"),
    "syn_indented_value": (synth(b_val="2"), ["_Z1a", "_Z1b"], 1, "body differs from line 1"),
}
all_cases = {   # --all: (first file, second file, extra args, wanted exit, wanted text)
    "all_disjoint": (synth(), other, [], 2, "no common kernels"),
    "all_vanished": (synth() + other, synth(), [], 1, "only in first: ['_Z9otherv']"),
    "all_new_not_allowed": (synth(), synth() + other, [], 1, "not allowed new kernels: ['_Z9otherv']"),
    "all_new_allowed": (synth(), synth() + other, ["--allow-new", "_Z9otherv"], 0, "2 IDENTICAL, 0 DIFFERENT"),
}
diag = {"end": "refers to another function end", "nometa": "no metadata block for kernel", "dupmeta": "two metadata blocks"}
bad = 0
tool = [sys.executable, os.path.join(here, "isa_diff.py")]
def verdict(name, r, want, text):
    global bad
    out = r.stdout.strip()
    ok = r.returncode == want and (text is None or text in out); bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: exit {r.returncode} (want {want}{', text ' + repr(text) if text else ''})  {out.splitlines()[-1][:160] if out else ''}")
with tempfile.TemporaryDirectory() as d:
    for name, (t, want) in cases.items():
        if t is None or t == txt: print(f"SKIP {name}: mutation not applicable"); bad += 1; continue
        p = os.path.join(d, name + ".s"); open(p, "w").write(t)
        verdict(name, subprocess.run(tool + [src, k, p, k], capture_output=True, text=True), want, diag.get(name))
    for name, (t, args, want, text) in syn_cases.items():
        p = os.path.join(d, name + ".s"); open(p, "w").write(t)
        verdict(name, subprocess.run(tool + [p] + args, capture_output=True, text=True), want, text)
    for name, (t1, t2, extra, want, text) in all_cases.items():
        p1, p2 = os.path.join(d, name + "_1.s"), os.path.join(d, name + "_2.s"); open(p1, "w").write(t1); open(p2, "w").write(t2)
        verdict(name, subprocess.run(tool + ["--all", p1, p2] + extra, capture_output=True, text=True), want, text)
total = len(cases) + len(syn_cases) + len(all_cases)
print(f"isa_diff selftest: {total - bad} / {total} as expected")
sys.exit(1 if bad else 0)
