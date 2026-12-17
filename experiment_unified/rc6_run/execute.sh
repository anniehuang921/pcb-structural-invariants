set -eu
source env.sh
python3 audit.py
python3 -u train.py >training.log
python3 verify.py
for n in a b0 b1 b2 c0 c1 c2; do python3 -u predict.py "$n" >"$n.log" 2>&1 & done
wait
for n in a b0 b1 b2 c0 c1 c2; do test -s "results/${n}time.csv"; done
bash finish.sh
python3 analysis.py
python3 tables.py
python3 figures.py
python3 compare.py
