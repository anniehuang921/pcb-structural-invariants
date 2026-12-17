set -eu
while [ ! -s results/p95_13.json ]; do sleep 3; done
for j in 0 1 2 3; do python stage2.py "$j" 4 >results/part$j.log 2>&1 & done
wait
python stage2.py merge 4
for role in validation test; do
 python infer.py "$role" s2
 python assess.py "$role" s2
done
