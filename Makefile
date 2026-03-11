# ─────────────────────────────────────────────────────────────────────────────
# GNU Makefile — gpu_blur
# Requires: GNU make (choco install make), CUDA Toolkit (nvcc)
#           stb_image.h / stb_image_write.h in src/
#
# Usage:
#   make          # build
#   make run      # build + execute
#   make clean    # remove build artifacts
#
# Override CUDA path if needed:
#   make CUDA_PATH="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4"
# ─────────────────────────────────────────────────────────────────────────────

# ── Paths ─────────────────────────────────────────────────────────────────────
CUDA_PATH ?= $(CUDA_PATH)
CUDA_INC  := $(CUDA_PATH)/include
CUDA_LIB  := $(CUDA_PATH)/lib/x64

# ── Toolchain ─────────────────────────────────────────────────────────────────
NVCC := nvcc

# ── Flags ─────────────────────────────────────────────────────────────────────
NVCCFLAGS := -std=c++17 -O2 \
             -I"$(CUDA_INC)" \
             -Isrc \
             -L"$(CUDA_LIB)" \
             -lnppc -lnppif -lnppig -lnppim -lnppisu -lnpps

# ── Output ────────────────────────────────────────────────────────────────────
OUTDIR := bin
TARGET := $(OUTDIR)/gpu_blur.exe

# ─────────────────────────────────────────────────────────────────────────────
.PHONY: all dirs run clean

all: dirs $(TARGET)
	@echo Build succeeded: $(TARGET)

dirs:
	@if not exist $(OUTDIR) mkdir $(OUTDIR)
	@if not exist input     mkdir input
	@if not exist output    mkdir output

$(TARGET): src/main.cu src/stb_image.h src/stb_image_write.h
	$(NVCC) $(NVCCFLAGS) src/main.cu -o $(TARGET)

run: all
	$(TARGET) input output

clean:
	@if exist $(OUTDIR) rmdir /S /Q $(OUTDIR)
	@echo Cleaned.
