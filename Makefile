MPICC ?= mpicc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra
.PHONY: all check

CFLAGS += -ffp-contract=off -fno-math-errno
all: build/pi build/compensated build/richardson

build/pi: pi_mpi.c | build
	$(MPICC) $(CFLAGS) $< -lm -o $@

build/compensated: pi_mpi.c | build
	$(MPICC) $(CFLAGS) -DCOMPENSATED=1 -DPI_N=8000000000LL $< -lm -o $@

build/richardson: pi_smooth.c | build
	$(MPICC) $(CFLAGS) -DPI_N=8192LL $< -lm -o $@

build/small: pi_mpi.c | build
	$(MPICC) $(CFLAGS) -DPI_N=101LL $< -lm -o $@

build/small-compensated: pi_mpi.c | build
	$(MPICC) $(CFLAGS) -DPI_N=101LL -DCOMPENSATED=1 $< -lm -o $@

check: all build/small build/small-compensated
	python3 check.py

build:
	mkdir -p $@
