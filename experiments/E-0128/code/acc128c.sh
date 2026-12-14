#!/bin/bash
# E-0128 p3e comparison-cell worker (gs15 aqrl_main). usage: acc128c.sh <gpu>. Claims lines "KV STATE MB SEED" from p3e/queue.txt via mkdir p3e/claims/<kv>-<state>_m<MB>_k<seed>.
# Same E-0125 fast path / p1d rules as acc128.sh. Before EACH job: GPU must be free (<1500 MiB used, no p3b acc128.sh worker on it), else wait.
G=$1; X=/SSD/actquant_rloop/E-0128; cd $X/p3e || exit 1; mkdir -p claims logs acc; export CUDA_VISIBLE_DEVICES=$G
free() { for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 1500 ] || return 1; sleep 20; done; ps aux | grep "[a]cc128.sh $G" >/dev/null && return 1; return 0; }
while read KV ST MB K; do
  TAG=${KV}-${ST}_m${MB}; [ -e claims/${TAG}_k$K ] && continue
  until free; do sleep 60; [ -e STOP ] && exit 0; done
  mkdir claims/${TAG}_k$K 2>/dev/null || continue
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p3e-${TAG}-k$K\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
  ( source $X/code125/env128a.sh; export TRITON_CACHE_DIR=/tmp/triton128c_${G}
    EXTRA=(--state fp32)  # fp32 state = vLLM native, no FQ (E125_FQ=1 asserts --s32 plan; p3h fix)
    if [ $ST != fp32 ]; then export E125_FQ=1; EXTRA=(--state $ST --s32 /SSD/actquant_rloop/E-0121/plans/plan_$ST.pt); export E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1; fi
    python -u $X/code125/run125.py --kv $KV "${EXTRA[@]}" --mb $MB --res $X/code125/reservation.json --items items/pilot118.json --k $K --cap 16384 --max-seqs 128 --util 0.85 --out acc --tag ${TAG}_k$K > logs/${TAG}_k$K.log 2>&1 && rm -rf acc/e67_* && \
    ( source $X/code125/env128as.sh; python $X/code125/score121.py acc/${TAG}_k${K}_pm.jsonl --out acc/pu_${TAG}_k$K.jsonl ) >> logs/${TAG}_k$K.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0128-p3e-${TAG}-k$K\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
  rm -rf /tmp/triton128c_${G}
done < queue.txt
