#!/bin/bash
# E-0128 p59 (gs15 aqrl_main). usage: p59acc.sh <gpu> <ARM> <ITEMS file in p59/> <KS comma> <TAG>   ARM: FP (fp32 state) | G (GGA@4+PW-S8 = plan_G9, fq125). BF16 weights (models/Qwen/Qwen3.5-4B), KV NONE (bf16), cap 100000.
G=$1; ARM=$2; IT=$3; KS=$4; TAG=$5; R=/SSD/actquant_rloop/E-0128; X=$R; cd $R || exit 1; OUT=p59/acc; mkdir -p $OUT p59/logs; export CUDA_VISIBLE_DEVICES=$G
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 300 ] || { echo "GPU $G busy ($U MiB)"; exit 3; }
s=$(date +%s); echo "{\"run_id\": \"E-0128-p59-${TAG}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $R/jobs_gs15.jsonl
source $R/code125/env128a.sh; export PYTHONPATH=$R/code52:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton59_${G}
export E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 E132_LS=0
COMMON=(--mb 0 --res $R/code125/reservation.json --items $R/p59/$IT --k $KS --cap 100000 --max-seqs ${MAXSEQS:-64} --util 0.90 --out $OUT --tag $TAG --model ${MODEL:-/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B} --seed-base 64000)
case $ARM in
  FP) export E125_FQ=0; CMD=(python -u $R/code52/run131.py --kv NONE --state fp32 "${COMMON[@]}");;
  G)  export E125_FQ=1; CMD=(python -u $R/code52/run131.py --kv NONE --state JG9 --s32 /SSD/actquant_rloop/E-0136/plans/plan_G9.pt --state-bytes 9088096 "${COMMON[@]}");;
esac
"${CMD[@]}" > p59/logs/${TAG}.log 2>&1 && ( python $R/code/score59.py $OUT/${TAG}_pm.jsonl --out $OUT/pu_${TAG}.jsonl ) >> p59/logs/${TAG}.log 2>&1
rc=$?; echo "{\"run_id\": \"E-0128-p59-${TAG}\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $R/jobs_gs15.jsonl
echo "=== tail p59/logs/${TAG}.log ==="; tail -40 p59/logs/${TAG}.log | cut -c1-300
rm -rf /tmp/triton59_${G}; exit $rc
