#!/bin/bash
# R4 correctness matrix (after Codex REVIEW_PLAN_20261217): every version x every dataset with the files that
# version must produce, exit codes checked, negative tests, selftest, compute-sanitizer.
# usage (on gpu4): bash jobC.sh <tag> <section>   sections: 1 2 3 4a 4b 4c 5 6 7a 7b 7c (each fits the 5-minute job limit)
set -u -o pipefail
tag=$1; sec=$2; cd ~/sgm/runs/$tag || exit 1
B=./sgm; DD=~/sgm/data; CMP="python3 $HOME/sgm/compare.py"; export OMP_NUM_THREADS=2
export PATH=/usr/local/cuda/bin:$PATH
# REVIEW_FIXES2 P2-4: exactly one source; the backend comes from the binary (HIP runtime linked vs CUDA ELF images inside),
# an unknown or ambiguous answer stops the job; the source and the binary must match the build manifest written by tools/build.sh
srcs=($(ls sgm.cu sgm_hip.cpp 2>/dev/null)); [ ${#srcs[@]} -eq 1 ] || { echo "need exactly one source (sgm.cu or sgm_hip.cpp), found: ${srcs[*]:-none}"; exit 2; }; SRC=${srcs[0]}
LDD=$(ldd $B 2>&1) || { echo "backend unknown: ldd $B failed"; exit 2; }
nh=$(grep -c libamdhip64 <<< "$LDD"); nc=$(cuobjdump --list-elf $B 2>/dev/null | grep -c 'sm_')
if [ $nh -gt 0 ] && [ $nc -eq 0 ]; then BACKEND=hip; elif [ $nh -eq 0 ] && [ $nc -gt 0 ]; then BACKEND=cuda
else echo "backend unknown (HIP runtime libraries linked: $nh, CUDA ELF images: $nc)"; exit 2; fi
case "$BACKEND:$SRC" in hip:sgm_hip.cpp|cuda:sgm.cu) ;; *) echo "backend $BACKEND does not match source $SRC"; exit 2 ;; esac
[ -f build.sha256 ] && [ "$(awk '{print $2}' build.sha256 | sort | tr '\n' ' ')" = "$(printf '%s\n' sgm $SRC | sort | tr '\n' ' ')" ] && sha256sum --quiet -c build.sha256 \
  || { echo "build.sha256 missing, or it does not list exactly $SRC and sgm, or their SHA-256 differ: not the binary built from this source"; exit 2; }
SAN=1; [ $BACKEND = hip ] && SAN=0   # HIP build (AMD): compute-sanitizer is NVIDIA-only; its parts are skipped and say so
echo "# jobC $(date -u +%FT%TZ) src $SRC $(sha256sum $SRC | cut -c1-12) binary $(sha256sum sgm | cut -c1-12) (build.sha256 verified) backend $BACKEND host $(hostname) job ${SLURM_JOB_ID:-none} gpu $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null)"
DISP=disp_left.i16,disp_right.i16,disp_final.i16
CEN=census_left.u64,census_right.u64
LS=L_right.u8,L_left.u8,L_down.u8,L_up.u8,L_downright.u8,L_downleft.u8,L_upright.u8,L_upleft.u8
need() { case $1 in
    cpu) echo C.u8,S.u16,$CEN,$DISP ;;
    W0) echo C.u8,S.u16,$LS,$CEN,$DISP ;;
    W1|W9q|W9|W9w) echo S.u16,$LS,$CEN,$DISP ;;   # W9: S of the real one-launch run + 8 L from per-direction re-runs of the same atomic kernel
    W0t|W4t|W5t|W6t) echo C.u8,$LS,$CEN,$DISP ;;
    *) echo $LS,$CEN,$DISP ;;
  esac; }
NP=0; NF=0; NU=0
# check <set> <version> [extra args...] : run with --dump, then compare.py with the required file list
check() {
  local set=$1 v=$2; shift 2; local o=$O/c; rm -rf $o $o.log $o.cmp; mkdir -p $o
  $B $DD/$set $v 2 --dump $o "$@" > $o.log 2>&1; local rc=$?
  local st
  if [ $rc -eq 64 ] && grep -q UNSUPPORTED $o.log; then st=UNSUPPORTED; NU=$((NU+1))
  elif [ $rc -ne 0 ]; then st="FAIL(run rc=$rc)"; NF=$((NF+1)); cat $o.log
  elif $CMP $DD/$set $o --need $(need $v) > $o.cmp 2>&1; then st=PASS; NP=$((NP+1))
  else st="FAIL(compare)"; NF=$((NF+1)); cat $o.log $o.cmp; fi
  echo "RESULT $set $v $* : $st $(grep -o 'aggregation: .*' $o.log) $(grep -o '結果：.*' $o.cmp 2>/dev/null)"
  rm -rf $o
}
# disponly <set> <version> : no dump; the binary itself requires and compares the three reference disparities
disponly() {
  local set=$1 v=$2; $B $DD/$set $v 2 > $O/d.log 2>&1; local rc=$?; local st
  if [ $rc -eq 64 ] && grep -q UNSUPPORTED $O/d.log; then st=UNSUPPORTED; NU=$((NU+1))
  elif [ $rc -eq 0 ] && grep -q "ALL MATCH" $O/d.log; then st=PASS; NP=$((NP+1))
  else st="FAIL(rc=$rc)"; NF=$((NF+1)); cat $O/d.log; fi
  echo "RESULT $set $v disp-only : $st"
}
O=$(mktemp -d "$PWD/out_${SLURM_JOB_ID:-x}_XXXXXX") || exit 2   # private scratch directory per invocation; only this one is removed at the end
prep() { "$@" || { echo "INVALID setup step failed: $*"; NF=$((NF+1)); return 1; }; }   # a failed setup makes the test count as failed, never as passed
cpd() { cp -r "$1" "$2" && chmod -R u+w "$2"; }   # copy of a dataset (the data tree on gpu4 is read-only, REVIEW_FIXES2 P1-1)
refsha() { awk -v n="$2" '$2 == n { print $1; c++ } END { exit c == 1 ? 0 : 1 }' $DD/$1/sha256.txt; }   # exactly one exact-name line
VERS=${VERS:-"W0 W1 W2 W3 W3s W4 W0t W4t W5 W6 W5t W6t W7"}
EDGE=$(cd $DD/edge && ls -d e_* | sort -t_ -k3)

on() { [ "$sec" = "$1" ]; }
if on 1; then
echo "## 1. selftest (path coverage, crafted WTA)"
$B selftest; rc=$?; echo "RESULT selftest rc=$rc"; [ $rc -eq 0 ] && NP=$((NP+1)) || NF=$((NF+1))
fi

if on 2; then
echo "## 2. C++ CPU reference vs Python reference (C, S, census, three disparities)"
for s in $(for e in $EDGE; do echo edge/$e; done) tiny cones teddy moto128 moto144; do check $s cpu; done
fi

if on 3; then
echo "## 3. every GPU version, every small set: 8 L planes, census, (C), three disparities"
for v in $VERS; do for s in $(for e in $EDGE; do echo edge/$e; done) tiny cones; do check $s $v; done; done
fi

if on 4a; then echo "## 4a. moto128: L planes by sha256 (32 lanes x 4)"; for v in $VERS; do check moto128 $v; done; fi
if on 4b; then echo "## 4b. moto144: L planes by sha256 (32 lanes x 8)"; for v in $VERS; do check moto144 $v; done; fi
if on 4c; then echo "## 4c. motofull: three disparities"; for v in $VERS; do disponly motofull $v; done; fi

if on 5; then
echo "## 5. block sizes and lane counts"
for s in edge/e_17x13_d16_rand edge/e_40x7_d16_rand edge/e_257x9_d144_rand edge/e_257x9_d256_rand tiny; do
  for v in ${V5:-W0 W3 W5 W6t}; do for b in 32 64 128; do check $s $v --block $b; done; done
  for l in 8 16 32; do check $s W5 --lanes $l; check $s W6 --lanes $l; done
done
fi

if on 6; then
echo "## 6. negative tests (each must be rejected)"
neg() { local want=$1; shift; "$@" > $O/n.log 2>&1; local rc=$?
  if [ "$want" = nonzero ] && [ $rc -ne 0 ] || [ "$rc" = "$want" ]; then echo "NEG ok   rc=$rc : $*"; NP=$((NP+1)); else echo "NEG FAIL rc=$rc (want $want) : $*"; NF=$((NF+1)); cat $O/n.log; fi; }
rm -rf $O/t1 $O/t2; prep cpd $DD/tiny $O/t1 && prep rm $O/t1/disp_right.i16 &&
neg 1 $B $O/t1 W5 2                                   # a reference is missing
prep cpd $DD/tiny $O/t2 && prep python3 - "$O/t2/disp_final.i16" <<'EOF' &&
import array, sys; p = sys.argv[1]; a = array.array('h', open(p,'rb').read()); a[5] = a[5] + 1; open(p,'wb').write(a.tobytes())
EOF
neg 3 $B $O/t2 W5 2                                   # a reference value is wrong
prep sh -c "head -c 100 $DD/tiny/disp_left.i16 > $O/t1/disp_right.i16" &&
neg 1 $B $O/t1 W5 2                                   # a reference is too short
prep cpd $DD/tiny $O/t3 && neg 64 $B $O/t3 W5 2 --dump $O/t3/   # dump into the data directory (on a copy)
cmp -s $O/t3/disp_left.i16 $DD/tiny/disp_left.i16 && { echo "NEG ok   copy untouched"; NP=$((NP+1)); } || { echo "NEG FAIL copy was overwritten"; NF=$((NF+1)); }
rm -rf $O/t3
neg 64 $B $DD/tiny W5 2 --block 16
neg 64 $B $DD/tiny W5 2 --block 48
neg 64 $B $DD/tiny W5 0
neg 64 $B $DD/tiny W5 2 --bogus
neg 64 $B $DD/tiny W3 2 --lanes 16                     # lanes only for half2 versions
neg 64 $B $DD/moto144 W7 2                             # no 16-lane Q=3 kernel
if [ $SAN -eq 0 ]; then for v in W4 W4t W8 W8b; do        # HIP build: CUDA-only versions must be refused, not run as something else
  $B $DD/tiny $v 2 > $O/n.log 2>&1; rc=$?
  if [ $rc -eq 64 ] && grep -q "UNSUPPORTED: $v uses CUDA-only features" $O/n.log; then echo "NEG ok   rc=64 $(grep -o 'UNSUPPORTED.*' $O/n.log)"; NP=$((NP+1)); else echo "NEG FAIL rc=$rc : $v on HIP"; NF=$((NF+1)); cat $O/n.log; fi; done; fi
# a required file is missing: first a complete output that passes, then exactly one file removed, then the diagnosis must name it
prep $B $DD/tiny W5 2 --dump $O/e > $O/e.log && prep $CMP $DD/tiny $O/e --need $(need W5) > /dev/null && prep rm $O/e/L_up.u8 && {
neg 1 $CMP $DD/tiny $O/e --need $(need W5)
grep -q 'L_up.u8' $O/n.log && [ $(grep -c '^\[缺\]' $O/n.log) -eq 1 ] && { echo "NEG ok   diagnosis names exactly the removed file: $(grep '^\[缺\]' $O/n.log)"; NP=$((NP+1)); } || { echo "NEG FAIL diagnosis"; NF=$((NF+1)); cat $O/n.log; }; }
neg 1 $CMP $DD/tiny $DD/tiny                           # same folder
rm -rf $O/t1 $O/t2 $O/e
fi

if [ $SAN -eq 0 ] && { on 7a || on 7b || on 7c; }; then echo "## $sec. SANITIZER skipped: compute-sanitizer is NVIDIA-only (HIP build)"; fi
if [ $SAN -eq 1 ] && { on 7a || on 7b; }; then
echo "## $sec. compute-sanitizer memcheck"
VS="W0 W1 W2 W3 W3s W4 W0t"; on 7b && VS=${VERS_7B:-"W4t W5 W6 W5t W6t W7"}
for tool in memcheck; do for v in $VS; do for s in tiny edge/e_257x9_d144_rand edge/e_17x13_d256_rand edge/e_1x1_d4_const; do
  compute-sanitizer --tool $tool --error-exitcode 99 $B $DD/$s $v 1 > $O/s.log 2>&1; rc=$?
  if [ $rc -eq 0 ]; then r=ok; NP=$((NP+1)); elif grep -q UNSUPPORTED $O/s.log; then r=UNSUPPORTED; NU=$((NU+1)); else r="FAIL rc=$rc"; NF=$((NF+1)); tail -20 $O/s.log; fi
  echo "SANITIZER $tool $v $s : $r $(grep -o 'ERROR SUMMARY.*' $O/s.log)"; done; done; done
fi
if [ $SAN -eq 1 ] && on 7c; then
echo "## 7c. compute-sanitizer racecheck, synccheck"
for tool in racecheck synccheck; do for v in ${VERS_7C:-W0 W3 W5 W6t W7}; do for s in tiny edge/e_257x9_d144_rand; do
  compute-sanitizer --tool $tool --error-exitcode 99 $B $DD/$s $v 1 > $O/s.log 2>&1; rc=$?
  if [ $rc -eq 0 ]; then r=ok; NP=$((NP+1)); elif grep -q UNSUPPORTED $O/s.log; then r=UNSUPPORTED; NU=$((NU+1)); else r="FAIL rc=$rc"; NF=$((NF+1)); tail -20 $O/s.log; fi
  echo "SANITIZER $tool $v $s : $r $(grep -o 'ERROR SUMMARY.*' $O/s.log)"; done; done; done

fi
if on 8; then   # Codex REVIEW_IMPL P2-B: the 16-byte census path at its boundaries (odd width, partial lanes, lane 248 at x=255/256/257, 16 lanes)
echo "## 8. vector census loads at the boundary: W5 (control), W5v, W5v2"
for v in W5 W5v W5v2; do
  for s in edge2/e_265x13_d192_rand edge2/e_265x13_d252_rand edge2/e_265x13_d256_rand edge/e_257x9_d132_rand edge/e_257x9_d196_rand; do check $s $v; done
  for s in edge/e_40x9_d128_ramp edge/e_257x9_d128_rand edge/e_257x9_d256_rand edge2/e_265x13_d256_rand; do check $s $v --lanes 16; done
done
[ $SAN -eq 0 ] && echo "SANITIZER skipped: compute-sanitizer not available on this platform"
[ $SAN -eq 1 ] && for v in W5v W5v2; do for a in "edge/e_257x9_d132_rand" "edge/e_257x9_d196_rand" "edge2/e_265x13_d192_rand" "edge2/e_265x13_d252_rand" "edge2/e_265x13_d256_rand" "edge/e_257x9_d256_rand --lanes 16"; do
  set -- $a; s1=$1; shift; compute-sanitizer --tool memcheck --error-exitcode 99 $B $DD/$s1 $v 1 "$@" > $O/s.log 2>&1; rc=$?
  [ $rc -eq 0 ] && { r=ok; NP=$((NP+1)); } || { r="FAIL rc=$rc"; NF=$((NF+1)); tail -20 $O/s.log; }
  echo "SANITIZER memcheck $v $a : $r $(grep -o 'ERROR SUMMARY.*' $O/s.log)"; done; done
fi
if on 9; then   # REVIEW_NEXT P1-3: W9 (atomic S, one launch) and W9q (same kernel, 8 launches) on every small set
echo "## 9. W9q / W9: S, 8 L, census, three disparities on every small set"
$B selftest > $O/st.log 2>&1; rc=$?; grep -E "atomic pack|selftest:" $O/st.log; [ $rc -eq 0 ] && NP=$((NP+1)) || { NF=$((NF+1)); cat $O/st.log; }
for v in ${V9:-W9q W9}; do for s in $(for e in $EDGE; do echo edge/$e; done) $(cd $DD/edge2 && ls -d e_* | sed 's|^|edge2/|') tiny cones; do check $s $v; done; done
fi
if on 9b; then
echo "## 9b. W9q / W9 on moto128, moto144 (S and 8 L by sha256), motofull (three disparities + S sha256 streamed through a fifo)"
for v in ${V9:-W9q W9}; do check moto128 $v; check moto144 $v; done
want=$(refsha motofull S.u16) || { echo "INVALID motofull sha256.txt has no single S.u16 line"; NF=$((NF+1)); }
for v in ${V9:-W9q W9}; do
  rm -f $O/fifo $O/S.sha; mkfifo $O/fifo || { echo "mkfifo failed"; NF=$((NF+1)); continue; }
  timeout 240 python3 -c "import hashlib,sys; h=hashlib.sha256(); n=0; f=open(sys.argv[1],'rb')
while True:
    b=f.read(1<<24)
    if not b: break
    h.update(b); n+=len(b)
open(sys.argv[2],'w').write(h.hexdigest()); open(sys.argv[3],'w').write(str(n))" $O/fifo $O/S.sha $O/S.len & pid=$!
  timeout 240 $B $DD/motofull $v 2 --dumpS $O/fifo > $O/f.log 2>&1; rc=$?; wait $pid; wrc=$?; got=$(cat $O/S.sha 2>/dev/null); len=$(cat $O/S.len 2>/dev/null)
  if [ $rc -eq 0 ] && [ $wrc -eq 0 ] && grep -q "ALL MATCH" $O/f.log && [[ "$got" =~ ^[0-9a-f]{64}$ ]] && [ "$got" = "$want" ] && [ "$len" = 3035136000 ]; then st=PASS; NP=$((NP+1)); else st=FAIL; NF=$((NF+1)); cat $O/f.log; fi
  echo "RESULT motofull $v disp+S-sha256 : $st (run rc=$rc, reader rc=$wrc, bytes $len, S sha256 $got, want $want)"
done
rm -f $O/fifo $O/S.sha $O/S.len
fi
if on 9c; then
echo "## 9c. W9: block sizes, repeated runs with other direction orders, negative tests, memcheck"
for s in edge/e_17x13_d16_rand edge/e_257x9_d144_rand edge/e_257x9_d256_rand edge2/e_265x13_d252_rand tiny; do
  for v in ${V9B:-W9}; do for b in 32 64 128; do check $s $v --block $b; done; done; done
for v in ${V9:-W9 W9q}; do for s in tiny cones edge/e_1x1_d4_const edge/e_257x9_d132_rand edge/e_257x9_d256_rand edge2/e_265x13_d256_rand moto128; do
  $B $DD/$s $v 2 --stress 20 > $O/x.log 2>&1; rc=$?
  if [ $rc -eq 0 ] && grep -q "stress: 20 / 20" $O/x.log && grep -q "ALL MATCH" $O/x.log; then st=PASS; NP=$((NP+1)); else st="FAIL(rc=$rc)"; NF=$((NF+1)); cat $O/x.log; fi
  echo "RESULT $s $v --stress 20 : $st $(grep -o 'stress: [0-9]* / [0-9]*' $O/x.log)"; done; done
# REVIEW_FIXES2 P2-3: the reference S (the data keeps only its sha256) comes from one normal run that must exit 0; the checker
# itself verifies the full digest and the size, then requires S = 0x0101 + 14 x reference in every cell (k = 14 fixed in advance).
# Its own selftest (truncated reference, wrong digest, k = 13, one changed cell must all fail) runs once and counts as one test.
v1=$(echo ${V9:-W9} | cut -d' ' -f1); NOZ="python3 $PWD/nozero_check.py"
gC=$(refsha cones S.u16) || { echo "INVALID cones sha256.txt has no single S.u16 line"; NF=$((NF+1)); gC=none; }
rm -rf $O/refS; prep $B $DD/cones $v1 2 --dump $O/refS > $O/refS.log 2>&1 && REFOK=1 || REFOK=0
for v in ${V9:-W9 W9q}; do for n in skip dup nozero; do
  o=$O/n; rm -rf $o; $B $DD/cones $v 2 --dump $o --neg $n > $O/n.log 2>&1; rc=$?
  sz=$(stat -c %s $o/S.u16 2>/dev/null); h=$(sha256sum $o/S.u16 2>/dev/null | cut -d' ' -f1)
  extra=ok; if [ $n = nozero ]; then
    if [ $REFOK = 1 ]; then extra=$($NOZ $o/S.u16 $O/refS/S.u16 $gC 10800000 14) || extra="bad: $extra"
      if [ -z "${NOZST:-}" ]; then NOZST=1; $NOZ --selftest $o/S.u16 $O/refS/S.u16 $gC 10800000 14 > $O/nst.log; src=$?; cat $O/nst.log
        [ $src -eq 0 ] && { echo "NEG ok   nozero checker rejects all four broken inputs"; NP=$((NP+1)); } || { echo "NEG FAIL nozero checker selftest"; NF=$((NF+1)); }; fi
    else extra="bad: no valid reference S"; fi; fi
  if [ $rc -eq 3 ] && grep -q "MISMATCH S" $O/n.log && [ "$sz" = 21600000 ] && [[ "$h" =~ ^[0-9a-f]{64}$ ]] && [[ "$gC" =~ ^[0-9a-f]{64}$ ]] && [ "$h" != "$gC" ] && [[ "$extra" == ok* ]]; then
    echo "NEG ok   $v --neg $n : rc=3, MISMATCH S, S.u16 complete ($sz bytes) with sha256 ${h:0:12} != reference ${gC:0:12} $extra"; NP=$((NP+1));
  else echo "NEG FAIL $v --neg $n : rc=$rc size=$sz sha=${h:0:12} $extra"; NF=$((NF+1)); cat $O/n.log; fi; rm -rf $o; done; done
# Output protection (REVIEW_FIXES P1-1, REVIEW_FIXES2 P1-1), only on copies: a collection $O/data with two datasets of different
# sizes (tiny 40x24, cones 450x375) and a third dataset $O/other/ds outside it. The input is always the tiny copy. Every
# output inside the collection, inside any dataset, or onto an existing name must be refused with rc 64 and its reason; both
# trees (names, types, sizes, link counts, contents) must be unchanged, checked with the full digest and a failing digest
# counted as a failure. A missing or empty directory outside works and gives the complete, correct output.
gS=$(refsha tiny S.u16) || gS=none
treesig() { local r; r=$( (cd "$1" && find . -printf '%p %y %s %n\n' | LC_ALL=C sort && find . -type f -exec sha256sum {} + | LC_ALL=C sort) | sha256sum ) || return 1; echo "${r%% *}"; }
P=$O/data; IN=$P/tiny
rm -rf $P $O/other $O/x $O/x2 $O/x3 $O/y $O/fresh; SETUP=0
prep mkdir -p $P $O/other/ds $O/x $O/x2 $O/x3 $O/y $O/fresh && prep cpd $DD/tiny $IN && prep cpd $DD/cones $P/cones && prep mkdir $IN/sub &&
prep cp $DD/tiny/meta.txt $O/other/ds/meta.txt && prep ln -s ../data/tiny $O/x/lnk_dir && prep ln -s ../data/tiny/disp_left.i16 $O/x/lnk_file &&
prep ln -s ../data/tiny/new3.u16 $O/x/dangling && prep ln $IN/disp_left.i16 $O/x/hard && prep ln -s ../data/tiny/disp_left.i16 $O/x2/disp_left.i16 &&
prep ln $IN/disp_left.i16 $O/x3/disp_left.i16 && prep cpd $DD/tiny/disp_left.i16 $O/y/disp_left.i16 && prep mkfifo $O/x/nofifo && prep ln -s ../y $O/x/lnk_out && SETUP=1
b1=$(treesig $P) && b2=$(treesig $O/other) && b3=$(treesig $O/y) || { echo "INVALID tree digest before the tests"; NF=$((NF+1)); SETUP=0; }
refuse() {   # refuse <what> <expected reason (grep -E)> <env/args...>: rc must be 64 and the message must give that reason
  local what=$1 why=$2; shift 2; env "$@" > $O/n.log 2>&1; local rc=$?
  if [ $rc -eq 64 ] && grep -qE -- "$why" $O/n.log; then echo "NEG ok   $what refused (rc=64): $(grep -m1 -E -- "$why" $O/n.log)"; NP=$((NP+1))
  else echo "NEG FAIL $what rc=$rc (want 64, reason /$why/)"; NF=$((NF+1)); cat $O/n.log; fi; }
if [ $SETUP = 1 ]; then
COLL="is inside the dataset collection"
for t in "$IN/disp_left.i16" "$IN/new_S.u16" "$IN/sub/new_S.u16" "$O/x/../data/tiny/new2.u16" "$O/x/lnk_dir/new.u16" "$P/cones/new_S.u16" "$P/new_S.u16"; do
  refuse "--dumpS ${t#$O/}" "$COLL" $B $IN $v1 1 --dumpS $t; done
refuse "--dumpS other/ds/new.u16 (a dataset outside the collection)" "is inside the dataset" $B $IN $v1 1 --dumpS $O/other/ds/new.u16
refuse "--dumpS x/lnk_file (symlink to a data file)" "cannot open .*refusing" $B $IN $v1 1 --dumpS $O/x/lnk_file
refuse "--dumpS x/dangling (dangling symlink)" "cannot open .*refusing" $B $IN $v1 1 --dumpS $O/x/dangling
refuse "--dumpS x/hard (hard link to a data file)" "exists and is not a FIFO" $B $IN $v1 1 --dumpS $O/x/hard
refuse "--dumpS y/disp_left.i16 (existing regular file outside)" "exists and is not a FIFO" $B $IN $v1 1 --dumpS $O/y/disp_left.i16
refuse "--dumpS x/nofifo (FIFO without a reader, wait 2 s)" "has no reader after 2 s" SGM_FIFO_WAIT=2 $B $IN $v1 1 --dumpS $O/x/nofifo
for d in "$P/cones" "$IN/sub" "$IN" "$P/newdir" "$P"; do refuse "--dump ${d#$O/}" "$COLL" $B $IN $v1 1 --dump $d; done
refuse "--dump other/ds/out (new directory inside a dataset outside the collection)" "is inside the dataset" $B $IN $v1 1 --dump $O/other/ds/out
refuse "--dump y (outside, holds an existing disp_left.i16)" "is not empty" $B $IN $v1 1 --dump $O/y
refuse "--dump x2 (holds a symlink to a data file)" "is not empty" $B $IN $v1 1 --dump $O/x2
refuse "--dump x3 (holds a hard link to a data file)" "is not empty" $B $IN $v1 1 --dump $O/x3
refuse "--dump x/lnk_out (symlink as the output directory)" "is not a directory \(or is a symlink\)" $B $IN $v1 1 --dump $O/x/lnk_out
refuse "--dump with --dumpS" "mutually exclusive" $B $IN $v1 1 --dump $O/fresh/both --dumpS $O/fresh/bothS
refuse "cpu --dumpS" "only apply to the GPU S versions" $B $IN cpu --dumpS $O/x/cpuS.u16
refuse "unknown version with --dump" "unknown version" $B $IN W99 1 --dump $O/x/W99out
refuse "W5 --dumpS (not an S version)" "only apply to the S versions" $B $IN W5 1 --dumpS $O/x/w5S.u16
left=""; for f in $O/fresh/both $O/fresh/bothS $O/x/cpuS.u16 $O/x/W99out $O/x/w5S.u16 $O/other/ds/out $P/newdir; do [ -e $f ] && left="$left ${f#$O/}"; done
[ -z "$left" ] && { echo "NEG ok   none of the refused runs created its output (7 names checked)"; NP=$((NP+1)); } || { echo "NEG FAIL refused runs still created:$left"; NF=$((NF+1)); }
a1=$(treesig $P) && a2=$(treesig $O/other) && a3=$(treesig $O/y) && [ "$a1" = "$b1" ] && [ "$a2" = "$b2" ] && [ "$a3" = "$b3" ] &&
  cmp -s $IN/disp_left.i16 $DD/tiny/disp_left.i16 && cmp -s $P/cones/disp_left.i16 $DD/cones/disp_left.i16 && cmp -s $O/y/disp_left.i16 $DD/tiny/disp_left.i16 &&
  { echo "NEG ok   collection, outside dataset and y unchanged (full digests ${a1:0:16} ${a2:0:16} ${a3:0:16}; disp_left of tiny, cones, y = originals)"; NP=$((NP+1)); } ||
  { echo "NEG FAIL a tree changed or could not be read: $b1/$a1 $b2/$a2 $b3/$a3"; NF=$((NF+1)); }
# allowed: a missing directory outside (created by the run) gives the complete, correct output
timeout 120 $B $IN $v1 1 --dump $O/fresh/run1 > $O/n.log 2>&1; rc=$?
[ $rc -eq 0 ] && $CMP $IN $O/fresh/run1 --need $(need $v1) > $O/c.cmp 2>&1 && { echo "RESULT --dump into a missing directory outside: PASS $(grep -o '結果：.*' $O/c.cmp)"; NP=$((NP+1)); } ||
  { echo "RESULT --dump into a missing directory outside: FAIL rc=$rc"; NF=$((NF+1)); cat $O/n.log $O/c.cmp; }
timeout 120 $B $DD/tiny $v1 1 --dumpS $O/x/okS.u16 > $O/n.log 2>&1; rc=$?; h=$(sha256sum $O/x/okS.u16 2>/dev/null | cut -d' ' -f1)
[ $rc -eq 0 ] && [[ "$gS" =~ ^[0-9a-f]{64}$ ]] && [ "$h" = "$gS" ] && { echo "RESULT --dumpS new file outside the data: PASS (S sha256 ${h:0:12} = reference)"; NP=$((NP+1)); } || { echo "RESULT --dumpS new file: FAIL rc=$rc sha ${h:0:12} want ${gS:0:12}"; NF=$((NF+1)); cat $O/n.log; }
# two writers started together on one new name (no barrier: they may or may not reach openat at the same moment); exactly one may win
( timeout 120 $B $DD/tiny $v1 1 --dumpS $O/x/race.u16 > $O/r1.log 2>&1; echo $? > $O/r1.rc ) & ( timeout 120 $B $DD/tiny $v1 1 --dumpS $O/x/race.u16 > $O/r2.log 2>&1; echo $? > $O/r2.rc ) & wait
rcs=$(cat $O/r1.rc $O/r2.rc | sort | tr '\n' ' '); h=$(sha256sum $O/x/race.u16 2>/dev/null | cut -d' ' -f1)
[ "$rcs" = "0 64 " ] && [ "$h" = "$gS" ] && { echo "NEG ok   two writers on one new --dumpS file: exit codes $rcs, file = reference"; NP=$((NP+1)); } || { echo "NEG FAIL two writers: exit codes $rcs sha ${h:0:12}"; NF=$((NF+1)); cat $O/r1.log $O/r2.log; }
# a reader that stops after reading 100 bytes: the reader must end normally and the writer must report the failed write (rc 1)
rm -f $O/p; prep mkfifo $O/p &&
{ timeout 60 python3 -c "import sys; f=open(sys.argv[1],'rb'); b=f.read(100); open(sys.argv[2],'w').write(str(len(b)))" $O/p $O/p.n & pid=$!
  timeout 120 $B $DD/cones $v1 1 --dumpS $O/p > $O/n.log 2>&1; rc=$?; wait $pid; prc=$?; got=$(cat $O/p.n 2>/dev/null)
  if [ $rc -eq 1 ] && grep -q "write failed" $O/n.log && [ $prc -eq 0 ] && [ "$got" = 100 ]; then echo "NEG ok   --dumpS reader closes after reading 100 bytes: writer rc=1 'write failed', reader rc=0"; NP=$((NP+1))
  else echo "NEG FAIL --dumpS early close: writer rc=$rc reader rc=$prc read $got"; NF=$((NF+1)); cat $O/n.log; fi; }
fi
rm -rf $P $O/other $O/x $O/x2 $O/x3 $O/y $O/fresh $O/p $O/p.n
[ $SAN -eq 0 ] && echo "SANITIZER skipped: compute-sanitizer not available on this platform"
[ $SAN -eq 1 ] && for v in ${V9:-W9q W9}; do for s in tiny edge/e_257x9_d144_rand edge/e_17x13_d256_rand edge/e_1x1_d4_const edge2/e_265x13_d252_rand; do
  compute-sanitizer --tool memcheck --error-exitcode 99 $B $DD/$s $v 1 > $O/s.log 2>&1; rc=$?
  if [ $rc -eq 0 ]; then r=ok; NP=$((NP+1)); else r="FAIL rc=$rc"; NF=$((NF+1)); tail -20 $O/s.log; fi
  echo "SANITIZER memcheck $v $s : $r $(grep -o 'ERROR SUMMARY.*' $O/s.log)"; done; done
fi
rm -rf $O
echo "## summary section $sec: PASS $NP  FAIL $NF  UNSUPPORTED $NU"
[ $NF -eq 0 ]   # Codex REVIEW_IMPL P1-B: a section with any failure exits non-zero
