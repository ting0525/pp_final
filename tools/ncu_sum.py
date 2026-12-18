import csv, sys
lines = open(sys.argv[1]).read().splitlines()
i = next(k for k, l in enumerate(lines) if l.startswith('"ID"'))
rows = list(csv.reader(lines[i:]))
h = rows[0]; ki, mi, vi, ui, ii = (h.index(x) for x in ('Kernel Name', 'Metric Name', 'Metric Value', 'Metric Unit', 'ID'))
want = sys.argv[2].split(',') if len(sys.argv) > 2 else ['Duration', 'DRAM Throughput', 'Memory Throughput', 'Compute (SM) Throughput', 'L2 Hit Rate', 'L1/TEX Hit Rate', 'Achieved Occupancy', 'Theoretical Occupancy', 'Registers Per Thread', 'Warp Cycles Per Issued Instruction', 'Waves Per SM', 'Executed Ipc Active']
for r in rows[1:]:
    if len(r) > vi and r[mi] in want: print(r[ii], r[ki][:28], r[mi], r[vi], r[ui])
