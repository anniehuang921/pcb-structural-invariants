set -e
while [ ! -s results/normal.json ]; do sleep 2; done
python assess.py validation
python infer.py test > results/infer_test.log
python assess.py test
