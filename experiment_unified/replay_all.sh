#!/usr/bin/env bash
# Run on a clean copy in a *new* directory to avoid mixing prior outputs.
set -euo pipefail
cd "$(dirname "$0")"
: "${PCB:?absolute path to DeepPCB/PCBData}"
[[ "$PCB" = /* && -f "$PCB/test.txt" ]] || exit 2
: "${RUN_DIR:?new absolute working directory outside the repository}"
[[ "$RUN_DIR" = /* && "$RUN_DIR" != "$PWD"* ]] || exit 2
mkdir "$RUN_DIR"
cp -R . "$RUN_DIR/experiment_unified"
cd "$RUN_DIR/experiment_unified"
bash run.sh "$(dirname "$PCB")"
shasum -a 256 -c audit/replay.sha256
for d in dense rc6_run rc7_fusion; do
  mv "$d/results" "$d/archive"
  mkdir "$d/results"
done
for d in dense rc6_run; do mv "$d/models" "$d/archive/models"; done
export CACHE="$RUN_DIR/dense_maps"
(cd dense && bash reproduce.sh)
(cd rc6_run && export CACHE="$RUN_DIR/context_maps" && bash execute.sh)
(cd rc7_fusion && bash run.sh && bash finish.sh && source env.sh && python3 extra.py)
python3 plot_curves.py
