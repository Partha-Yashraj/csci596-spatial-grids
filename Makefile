CC ?= cc
NVCC ?= nvcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
NVCCFLAGS ?= -O3 -std=c++17 --fmad=false -Xcompiler=-ffp-contract=off
CUDA_ARCH ?= sm_60
LDLIBS ?= -lm

.PHONY: all cuda check

all: build/rdf_cpu

cuda: build/rdf_cuda

build/rdf_input.o: src/rdf_input.c src/rdf.h
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) -ffp-contract=off -c -o $@ $<

build/rdf_cpu: src/rdf_cpu.c src/rdf.h build/rdf_input.o
	$(CC) $(CPPFLAGS) $(CFLAGS) -ffp-contract=off $(LDFLAGS) -o $@ $< build/rdf_input.o $(LDLIBS)

build/rdf_cuda: src/rdf_cuda.cu src/rdf.h src/rdf_grid.h build/rdf_input.o
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -arch=$(CUDA_ARCH) $(LDFLAGS) -o $@ $< build/rdf_input.o $(LDLIBS)

check: build/rdf_cpu
	./build/rdf_cpu tests/periodic.pos 2 4 > build/periodic.actual.csv
	diff -u tests/periodic.expected.csv build/periodic.actual.csv
