# usage: job3.sh tag "versions" "sets" [reps] [--check]   correctness on tiny/cones (with L planes), timing on sets
cd ~/sgm/runs/$1; B=./sgm; D=~/sgm/data; R=${4:-20}
for v in $2; do for s in tiny cones; do mkdir -p out/${v}_$s; $B $D/$s $v 3 --dump out/${v}_$s > out/log.txt; grep -E "MISM|FAIL" out/log.txt; echo "$v $s: $(python3 ~/sgm/compare.py $D/$s out/${v}_$s | grep -E '結果')"; done; done; rm -rf out
for s in $3; do for v in $2; do $B $D/$s $v $R | grep -E "^gpu|MISM|check: [AF]" | sed 's/  check: ALL MATCH reference disparities/  [match]/' | tr '\n' ' '; echo; done; done
