#!/bin/sh
set -eu
cd "$(dirname "$0")"
. ./env.sh
python prep.py
python preflight.py
python core.py >results/check.log
python stage1.py >results/cal.log
python infer.py validation >results/infer.log
sh follow.sh >results/follow.log
python checks.py >results/gate.log
python cal2.py >results/p95.log
for s in 7 11 13; do python refine.py "$s" >results/refine$s.log; done
sh run_o.sh >results/overlap.log
sh run2.sh >results/run2.log
python qa.py >results/qa.log
python guard.py >results/guard.log
python bench.py
python summarize.py 3
python cases.py 2
python -c 'from example import figure;figure()'
python charts.py all
python make_report.py
