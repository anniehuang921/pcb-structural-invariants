set -e
python overlap.py check
for j in 0 1 2; do python overlap.py cal "$j" 3 > results/ocal$j.log 2>&1 & done
wait
python overlap.py merge 3
for role in validation test; do python overlap.py "$role"; python assess.py "$role" o; done
