# E-0126 p4 clean bench (no profiler): b4c.sh <tag> <row> <auto key> [env ...] ; 600-s window as p3
tag=$1; row=$2; auto=$3; shift 3
IT=/SSD/actquant_rloop/work/rloop/experiments/E-0090/results/items/items.json,/SSD/actquant_rloop/work/rloop/experiments/E-0097/results/items/new200.json,/SSD/actquant_rloop/E-0100/short200.json
mkdir -p $A126/p4/bench
env $@ E126_S=1 E126_AUTO=$A126/p3/bench126s_rtx.json:$auto E93_MF=512 python -u $E126C/run126.py --row $row --name $tag --out $A126/p4/bench --items $IT --n 512 --cap 16384 --window 600 --no-rows 2>&1 | grep -E "finished|Error|error" | cut -c1-200
