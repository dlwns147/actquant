source /SSD/actquant_rloop/E-0126/code/env126v.sh
export CUDA_VISIBLE_DEVICES=0
V=/SSD/actquant_rloop/E-0126/p3/vcode; S=/tmp/claude-0/s/743460437743/scratchpad/p1
C="python -u $V/jsd126.py --traces $S/tr.json --items $S/items.json --util 0.75 --res $V/reservation.json"
$C --arm A0 --teacher --out $S/T_A0.pt > $S/log_T.txt 2>&1
for n in K3V3 MIX; do
 $C --arm PK --mb 1000 --kv MIX --kvplan $S/kv_$n.json --teacher-file $S/T_A0.pt --out $S/S_$n.pt > $S/log_$n.txt 2>&1
done
echo ALLDONE > $S/done.txt
