# Process-to-photon co-design: build and test entry points.
CC      ?= gcc
CFLAGS  ?= -O3 -march=native
PYTHON  ?= python3

.PHONY: all kmc test test-fast test-calibration clean

all: kmc

kmc: kmc/kmc

kmc/kmc: kmc/kmc.c
	$(CC) $(CFLAGS) -o $@ $< -lm

# fast checks (about 1 minute): optics, growth, KMC statistics, twin and generator smoke tests
test-fast: kmc
	$(PYTHON) tests/test_physics.py
	cd kmc && $(PYTHON) test_kmc.py
	$(PYTHON) tests/test_smoke.py

# calibration against published SiO2 densities (about 5 minutes on 2 cores)
test-calibration: kmc
	cd kmc && $(PYTHON) test_calibration.py

test: test-fast test-calibration

clean:
	rm -f kmc/kmc
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
