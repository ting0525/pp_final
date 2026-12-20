CXX ?= g++
NVCC ?= /usr/local/cuda/bin/nvcc
NVCCFLAGS ?= -O3 -std=c++17 -arch=sm_120 -Xcompiler "-Wall -Wextra"
CPPFLAGS += -Iinclude -Ithird_party
CXXFLAGS += -O3 -std=c++17 -Wall -Wextra
CPU_SIMD_FLAGS ?= -fopenmp -march=native

BUILD_DIR := build
CPU_OBJECT := $(BUILD_DIR)/src/sgm_v0_cpu.o
CPU_SIMD_OBJECT := $(BUILD_DIR)/src/sgm_v4_cpu_simd.o
IMAGE_OBJECT := $(BUILD_DIR)/src/image_io.o
CLI_OBJECT := $(BUILD_DIR)/src/main_cpu.o
TEST_OBJECT := $(BUILD_DIR)/tests/test_unit.o
HALF_OBJECT := $(BUILD_DIR)/tools/make_half.o
PNG2U8_OBJECT := $(BUILD_DIR)/tools/png_to_u8.o
GPU_OBJECTS := $(BUILD_DIR)/src/main_gpu.o $(BUILD_DIR)/src/sgm_v1_gpu.o $(BUILD_DIR)/src/sgm_v2_gpu.o \
               $(BUILD_DIR)/src/sgm_v2c_gpu.o $(BUILD_DIR)/src/sgm_v3_gpu.o
OBJECTS := $(CPU_OBJECT) $(CPU_SIMD_OBJECT) $(IMAGE_OBJECT) $(CLI_OBJECT) $(TEST_OBJECT) $(HALF_OBJECT) $(PNG2U8_OBJECT) $(GPU_OBJECTS)

LIBSGM_DIR ?= third_party_build/libSGM

.PHONY: all cpu gpu w_gpu libsgm test make_half png_to_u8 clean
all: cpu $(BUILD_DIR)/test_unit make_half png_to_u8

cpu: $(BUILD_DIR)/sgm_cpu

gpu: $(BUILD_DIR)/sgm_gpu

w_gpu: $(BUILD_DIR)/sgm_w

libsgm: $(BUILD_DIR)/bench_libsgm

test: $(BUILD_DIR)/test_unit
	./$(BUILD_DIR)/test_unit

make_half: $(BUILD_DIR)/make_half

png_to_u8: $(BUILD_DIR)/png_to_u8

$(BUILD_DIR)/sgm_cpu: $(CLI_OBJECT) $(CPU_OBJECT) $(CPU_SIMD_OBJECT) $(IMAGE_OBJECT)
	$(CXX) $(CPU_SIMD_FLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/sgm_gpu: $(GPU_OBJECTS) $(CPU_OBJECT) $(IMAGE_OBJECT)
	$(NVCC) $(NVCCFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/sgm_w: src/sgm.cu
	mkdir -p $(@D)
	$(NVCC) -O3 -std=c++17 -arch=sm_120 -lineinfo -Xcompiler -fopenmp $< -o $@

$(BUILD_DIR)/bench_libsgm: src/bench_libsgm.cu $(IMAGE_OBJECT)
	mkdir -p $(@D)
	$(NVCC) $(CPPFLAGS) -I$(LIBSGM_DIR)/include $(NVCCFLAGS) -include cstdint $^ $(LIBSGM_DIR)/build/src/libsgm.a -o $@

$(BUILD_DIR)/test_unit: $(TEST_OBJECT) $(CPU_OBJECT) $(IMAGE_OBJECT)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/make_half: $(HALF_OBJECT) $(IMAGE_OBJECT)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/png_to_u8: $(PNG2U8_OBJECT) $(IMAGE_OBJECT)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(CPU_SIMD_OBJECT): src/sgm_v4_cpu_simd.cpp
	mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(CPU_SIMD_FLAGS) -MMD -MP -c $< -o $@

$(BUILD_DIR)/%.o: %.cpp
	mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD_DIR)/%.o: %.cu
	mkdir -p $(@D)
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -MMD -MP -c $< -o $@

clean:
	rm -rf $(BUILD_DIR)

-include $(OBJECTS:.o=.d)
