#!/bin/bash
# usage: tools/build.sh <tag> cuda|hip   (run from sgm/)
# Uploads the source and the test scripts to ~/sgm/runs/<tag>/, builds there, and writes build.sha256 (full SHA-256 of the
# source and the binary) plus build.txt (backend and compile command). jobC.sh refuses to run unless build.sha256 verifies
# and names exactly one source of the backend it detects (REVIEW_FIXES2 P2-4).
#   cuda: src/sgm.cu -> nvcc -O3 -std=c++17 -arch=sm_120 -lineinfo -Xcompiler -fopenmp
#   hip : python amd/port.py src/sgm.cu amd/sgm_hip.cpp locally, then hipcc -O3 -std=c++17 --offload-arch=gfx1201 --save-temps
#         (temporaries in isa/) -Wl,-rpath,/opt/rocm/core-10.0/lib
set -e
tag=$1; be=$2
case "$be" in cuda|hip) ;; *) echo "usage: $0 <tag> cuda|hip"; exit 64 ;; esac
[ -n "$tag" ] || { echo "usage: $0 <tag> cuda|hip"; exit 64; }
here="$(cd "$(dirname "$0")" && pwd)"; R="$here/r.sh"; cd "$here/.."
"$R" run "test ! -e ~/sgm/runs/$tag || { echo 'runs/$tag already exists; pick a new tag'; exit 1; }; mkdir -p ~/sgm/runs/$tag" >/dev/null
for f in jobC.sh nozero_check.py runAllC.sh runAmdC.sh; do "$R" put tools/$f "sgm/runs/$tag/$f" >/dev/null; done
if [ $be = cuda ]; then
  "$R" put src/sgm.cu "sgm/runs/$tag/sgm.cu" >/dev/null
  CMD="nvcc -O3 -std=c++17 -arch=sm_120 -lineinfo -Xcompiler -fopenmp -Xptxas -v -o sgm sgm.cu"
  "$R" run "set -e -o pipefail; export PATH=/usr/local/cuda/bin:\$PATH; cd ~/sgm/runs/$tag; $CMD > build.log 2>&1 || { tail -20 build.log; exit 1; }; \
    grep -E 'error|warning|spill [1-9]' build.log | head -20 || true; sha256sum sgm.cu sgm > build.sha256; \
    printf 'backend cuda\ncommand %s\nnvcc %s\n' '$CMD' \"\$(nvcc --version | tail -1)\" > build.txt; cat build.sha256 build.txt"
else
  python amd/port.py src/sgm.cu amd/sgm_hip.cpp
  "$R" put amd/sgm_hip.cpp "sgm/runs/$tag/sgm_hip.cpp" >/dev/null
  CMD="hipcc -O3 -std=c++17 --offload-arch=gfx1201 --save-temps -Wl,-rpath,/opt/rocm/core-10.0/lib -o ../sgm ../sgm_hip.cpp"
  "$R" run "set -e -o pipefail; cd ~/sgm/runs/$tag; mkdir isa; cd isa; $CMD > ../build.log 2>&1 || { tail -20 ../build.log; exit 1; }; cd ..; \
    grep -E 'error|warning' build.log | head -20 || true; sha256sum sgm_hip.cpp sgm > build.sha256; \
    printf 'backend hip\ncommand (in isa/) %s\nhipcc %s\n' '$CMD' \"\$(hipcc --version 2>&1 | grep -m1 -i 'HIP version')\" > build.txt; cat build.sha256 build.txt"
fi
