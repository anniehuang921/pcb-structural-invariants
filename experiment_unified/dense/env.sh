export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../src
export PCB=${PCB:-/tmp/pcb-stage0-1214/PCBData}
export CACHE=${CACHE:-/tmp/unified_dense_maps}
mkdir -p "$CACHE" results models
cc -O3 -shared -fPIC ops.c -o ops.so
cc -O3 -shared -fPIC boot.c -o boot.so
