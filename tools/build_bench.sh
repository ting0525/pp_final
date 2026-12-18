cd ~/sgm && export PATH=/usr/local/cuda/bin:$PATH && nvcc -O3 -std=c++17 -arch=sm_120 -I libSGM/include libsgm_bench.cpp libSGM/build/src/libsgm.a -o libsgm_bench && echo built
