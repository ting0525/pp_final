#!/bin/bash
# upload the inputs, reference disparities and checksums (not the big intermediate volumes) to ~/sgm/data
R="$(cd "$(dirname "$0")" && pwd)/r.sh"
for d in tiny cones teddy moto128 moto144 motofull; do
  fs=""; for f in meta.txt left.u8 right.u8 truth.f32 disp_left.i16 disp_right.i16 disp_final.i16 sha256.txt; do [ -f data/$d/$f ] && fs="$fs data/$d/$f"; done
  [ $d = tiny ] && fs="$(ls data/tiny/* | tr '\n' ' ')"
  "$R" sync $fs "sgm/data/$d"
done
"$R" put compare.py sgm/compare.py
"$R" run "du -sh ~/sgm/data/*"
