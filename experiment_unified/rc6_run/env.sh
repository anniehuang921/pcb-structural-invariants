export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../src:../dense
export PCB=${PCB:-/tmp/pcb-stage0-1214/PCBData}
export CACHE=${CACHE:-/tmp/rc6maps}
mkdir -p "$CACHE" results models
cc -O3 -shared -fPIC ../dense/ops.c -o ops.so
cc -O3 -shared -fPIC ../dense/boot.c -o boot.so
