#!/usr/bin/env python3
"""B (REVIEW_NEXT_20261217 §3): mechanical CUDA -> HIP port of src/sgm.cu for the AMD Radeon AI PRO R9700 (gfx1201).
usage: python port.py ../src/sgm.cu sgm_hip.cpp
Every change is listed here; each pattern (and each CUDA API name) must match its expected number of times, or the port stops
and the destination file is not updated (an older destination file, if any, stays as it was).
  1. headers and runtime API names (cudaX -> hipX, plus the few that differ)
  2. lane masks are 64-bit in HIP (static_assert in amd_warp_sync_functions.h); wave32 uses the low 32 bits
  3. W4 / W4t (byte-SIMD video intrinsics) and W8 / W8b (__launch_bounds__ min blocks) are CUDA-specific:
     rejected as UNSUPPORTED (not silently mapped to another version); the second __launch_bounds__ argument is dropped
  4. the kernels assume 32-lane groups at most and a 32-wide wave: checked at run time (warpSize must be 32)
"""
import re, sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding='utf-8').read()

def rep(a, b, n=1, regex=False):
    global s
    k = len(re.findall(a, s)) if regex else s.count(a)
    if k != n: sys.exit(f"port: pattern {a!r} matched {k} times, expected {n}")
    s = re.sub(a, b, s) if regex else s.replace(a, b)

# 1. headers, API names
rep('#include <cuda_runtime.h>', '#include <hip/hip_runtime.h>')
rep('#include <cuda_fp16.h>', '#include <hip/hip_fp16.h>')
rep('cudaMallocHost', 'hipHostMalloc', 3)
rep('cudaFreeHost', 'hipHostFree', 3)
rep('cudaDeviceProp ', 'hipDeviceProp_t ')
# every other cudaX must be on this list of names whose hipX twin has the same meaning, each with its expected number of
# occurrences (REVIEW_FIXES P2-4): a new, removed or extra use of any API name stops the port until it is reviewed here
EXPECTED = {'cudaDeviceSynchronize': 7, 'cudaError_t': 1, 'cudaEventCreate': 1, 'cudaEventCreateWithFlags': 1, 'cudaEventDisableTiming': 1,
            'cudaEventElapsedTime': 5, 'cudaEventRecord': 8, 'cudaEventSynchronize': 1, 'cudaEvent_t': 1, 'cudaFree': 10,
            'cudaFuncAttributeMaxDynamicSharedMemorySize': 2, 'cudaFuncSetAttribute': 2, 'cudaGetDevice': 1, 'cudaGetDeviceProperties': 1,
            'cudaGetErrorString': 1, 'cudaGetLastError': 9, 'cudaMalloc': 10, 'cudaMemGetInfo': 3, 'cudaMemcpy': 23, 'cudaMemcpyAsync': 3,
            'cudaMemcpyDeviceToHost': 21, 'cudaMemcpyHostToDevice': 5, 'cudaMemset': 7, 'cudaMemsetAsync': 2, 'cudaStreamCreateWithFlags': 1,
            'cudaStreamNonBlocking': 1, 'cudaStreamSynchronize': 1, 'cudaStreamWaitEvent': 2, 'cudaStream_t': 4, 'cudaSuccess': 1}
import collections
found = collections.Counter(re.findall(r'\bcuda[A-Z]\w*', s))
if found != collections.Counter(EXPECTED):
    diff = {k: (found.get(k, 0), EXPECTED.get(k, 0)) for k in set(found) | set(EXPECTED) if found.get(k, 0) != EXPECTED.get(k, 0)}
    sys.exit(f"port: CUDA API names differ from the reviewed list (found, expected): {diff}")
n_api = sum(found.values())
s = re.sub(r'\bcuda([A-Z]\w*)', r'hip\1', s)
rep('CUDA error %s', 'HIP error %s')

# 2. 64-bit lane masks
rep('const u32 gmask = G == 32 ? 0xffffffffu : (((1u << G) - 1) << ((threadIdx.x % 32) & ~(G - 1)));',
    'const u64 gmask = G == 32 ? 0xffffffffull : (((1ull << G) - 1) << ((threadIdx.x % 32) & ~(G - 1)));', 3)
rep('__reduce_min_sync(0xffffffffu,', '__reduce_min_sync(0xffffffffull,', 3)

# 3. CUDA-only versions
for f in ['__vminu4(a, b)', '__vaddus4(a, b)', '__vsub4(a, b)', '__vadd4(a, b)']:
    rep(f'if (SIMD) return {f};', 'if (SIMD) __builtin_trap();   // W4 is not ported (CUDA video intrinsic)')
rep('__launch_bounds__(256, MINB)', '__launch_bounds__(256)')
rep('    for (auto &e : T) if (v == e.n) { c = {e.n, e.onfly, e.simd, e.out, e.conc}; return true; }',
    '    for (auto &e : T) if (v == e.n) { if (e.simd) return false; c = {e.n, e.onfly, e.simd, e.out, e.conc}; return true; }   // HIP: no W4/W4t')
rep('    if (v == "W8") {', '    if (v == "W8" || v == "W8b") return false;   // HIP: launch-bounds variants not ported\n    if (v == "W8") {')
rep('        Cfg c; if (!cfg_of(ver, c)) { fprintf(stderr, "unknown version %s\\n", ver.c_str()); return 64; }',
    '        if (ver == "W4" || ver == "W4t" || ver == "W8" || ver == "W8b") { printf("  UNSUPPORTED: %s uses CUDA-only features and is not ported\\n", ver.c_str()); return 64; }\n'
    '        Cfg c; if (!cfg_of(ver, c)) { fprintf(stderr, "unknown version %s\\n", ver.c_str()); return 64; }')

# 4. wave size check on the device actually used, only where the GPU is used (REVIEW_FIXES P2-4): before the selftest and
#    in the GPU path before any output is opened and before any allocation; CPU-only runs and the usage text do not touch the GPU.
#    The device line prints HIP's own field names (multiProcessorCount is not converted to CUs).
WAVE = ('static int hip_wave_check() {\n'
        '    int dev; hipDeviceProp_t prop; CK(hipGetDevice(&dev)); CK(hipGetDeviceProperties(&prop, dev));\n'
        '    printf("  device %d %s (%s), multiProcessorCount %d, warpSize %d, sharedMemPerBlock %zu, totalGlobalMem %.1f GB\\n", dev, prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.warpSize, (size_t)prop.sharedMemPerBlock, prop.totalGlobalMem / 1e9);\n'
        '    if (prop.warpSize != 32) { printf("  UNSUPPORTED: the kernels need a 32-wide wave (got %d)\\n", prop.warpSize); return 64; }\n'
        '    return 0;\n'
        '}\n')
rep('    if (argc == 2 && !strcmp(argv[1], "selftest")) return selftest();',
    '    if (argc == 2 && !strcmp(argv[1], "selftest")) { if (int w = hip_wave_check()) return w; return selftest(); }')
rep('        open_outputs();\n        size_t bytes = 0, mem_base',
    '        if (int w = hip_wave_check()) return w;   // before any output file, allocation or upload (REVIEW_FIXES2 P2-6)\n        open_outputs();\n        size_t bytes = 0, mem_base')
rep('int main(int argc, char **argv) {', WAVE + 'int main(int argc, char **argv) {')   # inserted last: it repeats the line above

# 5. HIP 7.15 has no __hmin2: element-wise min of the two fp16 lanes (all values are positive finite, no NaN / -0 cases)
rep('__hmin2(', 'hmin2_p(', 4)
rep('__device__ __forceinline__ __half2 asH(u32 v)',
    'typedef _Float16 f16x2_p __attribute__((ext_vector_type(2)));\n'
    '__device__ __forceinline__ __half2 hmin2_p(__half2 a, __half2 b) {\n'
    '    f16x2_p x, y; memcpy(&x, &a, 4); memcpy(&y, &b, 4); f16x2_p r = __builtin_elementwise_min(x, y); __half2 h; memcpy(&h, &r, 4); return h;\n'
    '}\n'
    '__device__ __forceinline__ __half2 asH(u32 v)')

s = '// GENERATED by amd/port.py from src/sgm.cu - do not edit; edit port.py instead.\n' + s
left = sorted(set(re.findall(r'\bcuda\w*|__v\w+4\b', s)))
if left: sys.exit(f"port: CUDA identifiers left: {left}; {dst} not written")
import os, tempfile   # all checks passed: write a temporary file next to dst and move it into place (a failed port never leaves a file)
fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(dst)), suffix='.tmp')
try:
    with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f: f.write(s)
    os.replace(tmp, dst)
except BaseException:
    if os.path.exists(tmp): os.unlink(tmp)   # a failed write or rename leaves neither a temporary file nor a changed destination
    raise
print(f"port: wrote {dst}; {n_api} CUDA API uses mapped ({len(found)} names, each with its reviewed count); no CUDA identifiers left")
