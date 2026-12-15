#!/bin/bash
# E-0126 p10: vLLM K3-LS20 teacher (E-0132 fq125 with E132_LS) on the p3 traces, then the engine's top-1 vs it. usage: p10_teacher.sh [LS=400]
LS=${1:-400}; O=$A126/p10; mkdir -p $O/vref $O/vcode $O/acc; cp -r $A126/p3/vcode/* $O/vcode/; cp /SSD/actquant_rloop/E-0132/code/fq125.py $O/vcode/fq125.py
TR=/SSD/actquant_rloop/E-0118/p6/traces118p6.json; IT=/SSD/actquant_rloop/E-0118/items/pilot118.json
if [ ! -s $O/vref/T_K3LS${LS}_m128.pt ]; then
( source /SSD/actquant_rloop/E-0128/code125/env128a.sh; export TRITON_CACHE_DIR=/tmp/triton_p10v E125_FQ=1 E132_LS=$LS; cd $O/vcode
  python -u jsd126.py --traces $TR --items $IT --n 8 --tmax 1024 --teacher --util 0.75 --res $O/vcode/reservation.json --arm SPK --mb 128 --kv K3 --sched-arm S20 --s32 $A126/plans/plan_S20.pt --out $O/vref/T_K3LS${LS}_m128.pt 2>&1 | tail -5 | cut -c1-300 )
fi
E126_S=1 E126_AUTO=$A126/p3/bench126s_rtx.json:auto_max E93_MF=128 E126_LS=$LS python -u $E126C/acc126.py K3S20 $O/vref/T_K3LS${LS}_m128.pt $TR $IT $O/acc/K3LS${LS}_vs_T.json 2>&1 | grep -E "agree|Error|Traceback" | tail -3 | cut -c1-400
# controls: the same engine arm without LS (S20 from token 0) vs the K3S20 teacher of p3, and vs this LS teacher
E126_S=1 E126_AUTO=$A126/p3/bench126s_rtx.json:auto_max E93_MF=128 python -u $E126C/acc126.py K3S20 $A126/p3/vref/T_K3S20_m128.pt $TR $IT $O/acc/K3S20_vs_Tk3s20.json 2>&1 | grep -E "agree|Error|Traceback" | tail -3 | cut -c1-400
E126_S=1 E126_AUTO=$A126/p3/bench126s_rtx.json:auto_max E93_MF=128 python -u $E126C/acc126.py K3S20 $O/vref/T_K3LS${LS}_m128.pt $TR $IT $O/acc/K3S20_vs_T.json 2>&1 | grep -E "agree|Error|Traceback" | tail -3 | cut -c1-400
