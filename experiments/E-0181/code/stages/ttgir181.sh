source /SSD/actquant_rloop/E-0181/code/stages/env181.sh
EQ_A=$1 EQ_B=$2 E171_PT=${3:-0} python3 -u /SSD/actquant_rloop/E-0181/code/ttgir181.py 2>&1 | tail -8
