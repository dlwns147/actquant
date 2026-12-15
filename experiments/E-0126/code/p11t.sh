#!/bin/bash
# E-0126 p11 top-1 agreement: per row, vLLM teacher (jsd126 --teacher, K3 + the row's state plan, fq125) on the first 8 vLLM seed-0 traces of that row with >= 1024 tokens (T 1024),
# then the packed engine teacher-forced along them (acc126.py). usage: p11t.sh <gpu> ; run inside aqrl_main with the job126-style env sourced for the engine part.
G=$1; A=/SSD/actquant_rloop/E-0126; O=$A/p11/t; mkdir -p $O/vref $O/acc $O/vcode; export CUDA_VISIBLE_DEVICES=$G
cp -r $A/p3/vcode/* $O/vcode/; cp /SSD/actquant_rloop/E-0132/code/fq125.py $O/vcode/fq125.py
IT=/SSD/actquant_rloop/E-0136/items_f/fresh120.json
declare -A PL=([K3A7]="plan_A7 6999648" [K3G7]="plan_G7 6998368" [K3A12]="plan_A12 11999840" [K3G12]="plan_G12 11996000")
for ROW in K3A7 K3G7 K3A12 K3G12; do
  set -- ${PL[$ROW]}; PF=$1; PB=$2
  python3 - $A/p11/vllm/${ROW}_k0_pm.jsonl $O/tr_$ROW.json <<'P'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]; rows = [r for r in rows if len(r['gen_ids']) >= 1024][:8]
json.dump([dict(id=r['id'], n_in=r['n_in'], gen_ids=r['gen_ids']) for r in rows], open(sys.argv[2], 'w')); print(len(rows), 'traces')
P
  if [ ! -s $O/vref/T_$ROW.pt ]; then
    ( source /SSD/actquant_rloop/E-0128/code125/env128a.sh; export TRITON_CACHE_DIR=/tmp/triton_p11t E125_FQ=1 E132_LS=0; cd $O/vcode
      python -u jsd126.py --traces $O/tr_$ROW.json --items $IT --n 8 --tmax 1024 --teacher --util 0.75 --res $O/vcode/reservation.json --arm SPK --mb 128 --kv K3 --sched-arm $ROW --state-bytes $PB --s32 $A/plans/$PF.pt --out $O/vref/T_$ROW.pt 2>&1 | tail -3 | cut -c1-300 )
  fi
  ( source /SSD/actquant_rloop/work/e98u_code/code/env_x19.sh; export E126C=$A/code A126=$A E126_PLANDIR=$A/plans TRITON_CACHE_DIR=$A/triton; export PYTHONPATH=$E126C:$PYTHONPATH; cd $TF5
    E126_S=1 E126_AUTO=$A/p3/bench126s_rtx.json:auto_max E93_MF=128 python -u $E126C/acc126.py $ROW $O/vref/T_$ROW.pt $O/tr_$ROW.json $IT $O/acc/${ROW}_vs_T.json 2>&1 | grep -E "agree|Error|Traceback" | tail -3 | cut -c1-300 )
done
