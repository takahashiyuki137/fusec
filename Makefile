# fusec - layer-1 fusion compiler
CC      ?= cc
CFLAGS  ?= -O2
WARN     = -std=c11 -Wall -Wextra -Wshadow -Wstrict-prototypes -Wno-unused-parameter
SRC      = src/common.c src/expr.c src/parse.c src/sema.c src/circ.c src/sched.c src/lower.c src/emit.c src/irjson.c \
           src/export.c src/dump.c src/scan.c src/main.c
HOME_DEF = -DFUSEC_DEFAULT_HOME='"$(abspath .)"'

all: fusec

fusec: $(SRC) src/model.h runtime/fz_qsim.h runtime/fz_abi.h
	$(CC) $(WARN) $(CFLAGS) $(HOME_DEF) $(SRC) -o $@ -lm

test: fusec
	sh tests/run_tests.sh

audit: fusec
	sh tools/audit.sh

crosscheck: fusec
	python3 tests/crosscheck/brian_check.py --fusec ./fusec
	python3 tests/crosscheck/qiskit_check.py --fusec ./fusec
	python3 tests/crosscheck/cudaq_check.py --fusec ./fusec

fuzz: fusec
	python3 tests/fuzz.py --n 4000 --run 100
	python3 tests/fuzz_scan.py --n 3000

bench: fusec
	python3 bench/baseline_python.py

clean:
	rm -rf fusec build

.PHONY: all test audit crosscheck fuzz bench clean
