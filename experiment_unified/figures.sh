#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${PCB:?absolute path to PCBData}"
export CACHE="$(mktemp -d)"
sh hw3_pcb_figures/run.sh
(cd rc7_fusion && python3 chart.py)
(cd rc6_run && source env.sh && python3 -c 'from figures import examples; examples()')
python3 plot_curves.py
