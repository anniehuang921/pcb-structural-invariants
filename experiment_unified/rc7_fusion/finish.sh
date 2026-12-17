set -eu
source env.sh
python3 adapt.py
python3 assess7.py validation f > validation.log
python3 assess7.py test f > test.log
python3 summary7.py
python3 compare.py
