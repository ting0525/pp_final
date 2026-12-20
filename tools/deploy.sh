#!/bin/bash
# usage: tools/deploy.sh <tag>   (run from sgm/)  upload src/sgm.cu to ~/sgm/runs/<tag>/ and build it on gpu4 (CUDA only;
# for test runs prefer tools/build.sh <tag> cuda|hip, which also uploads jobC.sh and its helpers)
set -e
tag=$1; [ -n "$tag" ] || { echo "usage: $0 <tag>"; exit 64; }
R="$(cd "$(dirname "$0")" && pwd)/r.sh"
"$R" run "mkdir -p ~/sgm/runs/$tag" >/dev/null
"$R" put src/sgm.cu "sgm/runs/$tag/sgm.cu" >/dev/null
"$R" run "set -e; export PATH=/usr/local/cuda/bin:\$PATH; cd ~/sgm/runs/$tag; sha256sum sgm.cu | cut -c1-12; \
  nvcc -O3 -std=c++17 -arch=sm_120 -lineinfo -Xcompiler -fopenmp -Xptxas -v -o sgm sgm.cu 2>&1 | grep -E 'error|warning|spill|registers' | grep -E 'error|warning|agg_kernel|wta_kernel|spill [1-9]' | head -40 || true; ls -la sgm; sha256sum sgm.cu sgm > build.sha256"   # manifest checked by jobC.sh (REVIEW_FIXES2 P2-4); tools/build.sh also uploads the test scripts
