# E-0126 p6 serving bench: b6.sh <tag> <row> <auto key> <N pool> [env ...]   600-s window, pool of N items (first 512 = p4 stream), continuous refill (sched98t)
tag=$1; row=$2; auto=$3; N=$4; shift 4
IT=/SSD/actquant_rloop/work/rloop/experiments/E-0090/results/items/items.json,/SSD/actquant_rloop/work/rloop/experiments/E-0097/results/items/new200.json,/SSD/actquant_rloop/E-0100/short200.json
[ -f $A126/p6/pool$N.json ] || { mkdir -p $A126/p6; python $E126C/mkpool126.py $A126/p6/pool$N.json $N $IT; }
mkdir -p $A126/p6/bench $A126/p7
env $@ E126_PROF_AT=${PAT:-200} E126_PROF_S=3 E126_PROF_OUT=$A126/p7/prof_$tag.txt E126_S=1 E126_AUTO=$A126/p3/bench126s_rtx.json:$auto E93_MF=512 python -u $E126C/prof126.py --row $row --name $tag --out $A126/p6/bench --items $A126/p6/pool$N.json --n $N --cap 16384 --window ${W6:-300} --no-rows 2>&1 | tee $A126/p6/full_$tag.log | grep -E "finished|Error|error|e98t\]" | tail -12 | cut -c1-260
