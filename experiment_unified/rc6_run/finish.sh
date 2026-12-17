set -e
source env.sh
python3 build_eval.py
for role in validation test; do
 for n in a b0 b1 b2 c0 c1 c2; do python3 evaluate6.py $role $n >results/$role-$n.log & done
 wait
done
python3 summary6.py
python3 bench6.py
