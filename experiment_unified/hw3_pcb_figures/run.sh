#!/bin/sh
set -eu
cd "$(dirname "$0")"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
test -f ../dense/ops.so || cc -O3 -shared -fPIC ../dense/ops.c -o ../dense/ops.so -lm
python3 build.py "$@"
