set -e; export PATH=/usr/local/cuda/bin:$PATH; cd ~/sgm/libSGM; git log -1 --format='%h %cd' 
cd build 2>/dev/null || { mkdir -p build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 "-DCMAKE_CUDA_FLAGS=-include cstdint" "-DCMAKE_CXX_FLAGS=-include cstdint" > cmake.log 2>&1; }; make -j2 2>&1 | grep -E "error|Built target"; ls src/*.a
cd ~/sgm && nvcc -O3 -std=c++17 -arch=sm_120 -I libSGM/include libsgm_bench.cpp libSGM/build/src/libsgm.a -o libsgm_bench && ls -la libsgm_bench
