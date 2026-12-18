source /SSD/actquant_rloop/E-0126/code/env126v.sh
export CUDA_VISIBLE_DEVICES=1
V=/SSD/actquant_rloop/E-0126/p3/vcode; P=/tmp/claude-0/s/743460437743/scratchpad/p1; O=/tmp/claude-0/s/710545834335/scratchpad/m; K=/SSD/actquant_rloop/work/rloop/experiments/E-0151/code/kv
python -u $V/jsd126.py --traces $P/tr.json --items $P/items.json --util 0.75 --res $V/reservation.json --arm A0 --teacher --out $O/T_A0.pt > $O/log_T.txt 2>&1
for f in $K/kv_X*.json; do n=$(basename $f .json); n=${n#kv_}
 python -u $V/jsd126.py --traces $P/tr.json --items $P/items.json --util 0.75 --res $V/reservation.json --arm PK --mb 1000 --kv MIX --kvplan $f --teacher-file $O/T_A0.pt --out $O/S_$n.pt > $O/log_$n.txt 2>&1
done
echo ALLDONE > $O/done.txt
