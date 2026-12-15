# E-0126 p8 accuracy spot check: acc.sh <arm> <tag> "<env>" [n=120]   first n MATH items (E-0090), cap 16384, no window, rows -> $A126/p8/acc/<tag>.jsonl
arm=$1; tag=$2; VAR=$3; n=${4:-120}; mkdir -p $A126/p8/acc
IT=/SSD/actquant_rloop/work/rloop/experiments/E-0090/results/items/items.json
env $VAR E126_S=1 E126_AUTO=$A126/p3/bench126s_rtx.json:auto_max E93_MF=512 python -u $E126C/run126.py --row $arm --name $tag --out $A126/p8/acc --items $IT --n $n --cap 16384 2>&1 | grep -E "finished|Error|error|Traceback" | tail -3 | cut -c1-250
