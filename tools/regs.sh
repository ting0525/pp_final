cd ~/sgm/runs/$1; export PATH=/usr/local/cuda/bin:$PATH; T=/tmp/pt_$USER.txt
nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler -fopenmp -Xptxas -v -o /tmp/sgm_x_$USER sgm.cu > $T 2>&1
python3 - $T <<'PY'
import re,sys
t=open(sys.argv[1]).read()
for blk in t.split("Compiling entry function")[1:]:
    name=re.search(r"'(\w+)'",blk).group(1); m=re.search(r"Used (\d+) registers",blk); s=re.search(r"(\d+) bytes spill stores",blk)
    print(m.group(1) if m else '?', 'spill', s.group(1) if s else '?', name)
PY
rm -f /tmp/sgm_x_$USER $T
