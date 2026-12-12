CXX ?= g++
CPPFLAGS += -Iinclude -Ithird_party
CXXFLAGS += -O3 -std=c++17 -Wall -Wextra

BUILD_DIR := build
CPU_OBJECT := $(BUILD_DIR)/src/sgm_v0_cpu.o
IMAGE_OBJECT := $(BUILD_DIR)/src/image_io.o
CLI_OBJECT := $(BUILD_DIR)/src/main_cpu.o
TEST_OBJECT := $(BUILD_DIR)/tests/test_unit.o
HALF_OBJECT := $(BUILD_DIR)/tools/make_half.o
OBJECTS := $(CPU_OBJECT) $(IMAGE_OBJECT) $(CLI_OBJECT) $(TEST_OBJECT) $(HALF_OBJECT)

.PHONY: all cpu test make_half clean
all: cpu $(BUILD_DIR)/test_unit make_half

cpu: $(BUILD_DIR)/sgm_cpu

test: $(BUILD_DIR)/test_unit
	./$(BUILD_DIR)/test_unit

make_half: $(BUILD_DIR)/make_half

$(BUILD_DIR)/sgm_cpu: $(CLI_OBJECT) $(CPU_OBJECT) $(IMAGE_OBJECT)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/test_unit: $(TEST_OBJECT) $(CPU_OBJECT) $(IMAGE_OBJECT)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/make_half: $(HALF_OBJECT) $(IMAGE_OBJECT)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/%.o: %.cpp
	mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

clean:
	rm -rf $(BUILD_DIR)

-include $(OBJECTS:.o=.d)
