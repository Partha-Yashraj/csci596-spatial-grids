CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
LDLIBS ?= -lm

.PHONY: all check

all: build/rdf_cpu

build/rdf_cpu: src/rdf_cpu.c
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)

check: build/rdf_cpu
	./build/rdf_cpu tests/periodic.pos 2 4 > build/periodic.actual.csv
	diff -u tests/periodic.expected.csv build/periodic.actual.csv
