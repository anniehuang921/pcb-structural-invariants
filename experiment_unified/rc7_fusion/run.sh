set -eu
source env.sh
python3 -u fusion.py init >init.log
for j in 0 1 2 3 4 5 6 7; do python3 -u fusion.py $j 8 >"$j.log" 2>&1 & done
wait
python3 fusion.py merge 8
