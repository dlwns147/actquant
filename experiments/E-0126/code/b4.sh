# E-0126 p4 bench: b4.sh <tag> <row> <auto key> "<extra env>" : 300-s window run + kernel profile at 170 s (same items / cap / MF as p3)
tag=$1; row=$2; auto=$3; shift 3
IT=/SSD/actquant_rloop/work/rloop/experiments/E-0090/results/items/items.json,/SSD/actquant_rloop/work/rloop/experiments/E-0097/results/items/new200.json,/SSD/actquant_rloop/E-0100/short200.json
mkdir -p $A126/p4/bench
env $@ E126_PROF_AT=${PAT:-170} E126_PROF_S=3 E126_PROF_OUT=$A126/p4/prof_$tag.txt E126_S=1 E126_AUTO=$A126/p3/bench126s_rtx.json:$auto E93_MF=512 python -u $E126C/prof126.py --row $row --name $tag --out $A126/p4/bench --items $IT --n 512 --cap 16384 --window ${WIN:-300} --no-rows 2>&1 | grep -v Warn | tail -22 | cut -c1-200
