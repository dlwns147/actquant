#!/bin/bash
# E-0126 p11 worker (gs15 aqrl_main). usage: p11w.sh <gpu> <queue>; queue lines "KIND ROW SEED" (KIND v = vLLM fq125 path via p11v1.sh, e = packed engine run126).
# Claims by mkdir; each job needs the GPU < 1500 MiB (x3). Several workers on different GPUs may share one queue.
G=$1; Q=$2; A=/SSD/actquant_rloop/E-0126; J=$A/jobs.jsonl; mkdir -p $A/p11/claims $A/p11/eng $A/logs; export CUDA_VISIBLE_DEVICES=$G
free() { for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 1500 ] || return 1; sleep 15; done; return 0; }
declare -A PL=([K3A7]="plan_A7 6999648" [K3G7]="plan_G7 6998368" [K3A12]="plan_A12 11999840" [K3G12]="plan_G12 11996000")
while read KIND ROW K; do
  [ -z "$KIND" ] && continue; TAG=${KIND}_${ROW}_k$K; [ -e $A/p11/claims/$TAG ] && continue
  until free; do [ -e $A/p11/STOP ] && exit 0; sleep 60; done
  mkdir $A/p11/claims/$TAG 2>/dev/null || continue
  RID=E-0126-p11-$TAG; s=$(date +%s); echo "{\"run_id\": \"$RID\", \"event\": \"started\", \"t\": $s, \"gpu\": $G, \"gpu_type\": \"RTX PRO 6000\"}" >> $J
  set -- ${PL[$ROW]}; PF=$1; PB=$2
  if [ $KIND = v ]; then
    ( source /SSD/actquant_rloop/E-0128/code125/env128a.sh; export PYTHONPATH=/SSD/actquant_rloop/E-0132/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton126v_${G}
      export E132_LS=0 E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1
      cd /SSD/actquant_rloop/E-0136; OUT=$A/p11/vllm; mkdir -p $OUT
      python -u /SSD/actquant_rloop/E-0132/code/run125.py --kv K3 --state $ROW --s32 /SSD/actquant_rloop/E-0136/plans2/$PF.pt --state-bytes $PB --mb 0 --res /SSD/actquant_rloop/E-0128/code125/reservation.json --items items_f/fresh120.json --k $K --cap 16384 --max-seqs 128 --util 0.85 --out $OUT --tag ${ROW}_k$K > $A/logs/$RID.log 2>&1 && rm -rf $OUT/e67_* && \
      ( source /SSD/actquant_rloop/E-0128/code125/env128as.sh; python /SSD/actquant_rloop/E-0128/code125/score121.py $OUT/${ROW}_k${K}_pm.jsonl --out $OUT/pu_${ROW}_k$K.jsonl ) >> $A/logs/$RID.log 2>&1 )
  else
    ( source /SSD/actquant_rloop/work/e98u_code/code/env_x19.sh; export E126C=$A/code A126=$A E126_PLANDIR=$A/plans TRITON_CACHE_DIR=$A/triton; export PYTHONPATH=$E126C:$PYTHONPATH; cd $TF5
      E126_S=1 E126_AUTO=$A/p3/bench126s_rtx.json:auto_max E93_MF=512 E126_SEED=$((64000 + K)) python -u $E126C/run126.py --row $ROW --name ${ROW}_k$K --out $A/p11/eng --items /SSD/actquant_rloop/E-0136/items_f/fresh120.json --n 120 --cap 16384 > $A/logs/$RID.log 2>&1 )
  fi
  rc=$?; e=$(date +%s); echo "{\"run_id\": \"$RID\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"where\": \"gs15 gpu $G\"}" >> $J
  rm -rf /tmp/triton126v_${G}
done < $Q
