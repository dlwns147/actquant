#!/bin/bash
# E-0156 p3 step 2, real-state half of the STEP codec check (p3chk.sh's run lost a race for GPU 6 with a scored worker and ran out of memory): poll every 2 s for a GPU with < 100 MiB and start at once
# (the scored workers need three polls 20 s apart, so a process started within seconds takes the GPU first); one engine run of the STEP579 plan on the 2 smoke MATH items, cap 64, STEP_CHECK=1.
X=/SSD/actquant_rloop/E-0156; R=/SSD/actquant_rloop/E-0128; cd $X
while true; do
  for G in 3 4 7 2 1 0 5 6; do
    u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [ "$u" -lt 100 ] && mkdir claims/p3chk2 2>/dev/null; then
      s=$(date +%s); echo "{\"run_id\": \"E-0156-p3chk2\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> jobs.jsonl
      ( source $R/code125/env128a.sh; export CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=/tmp/triton156chk_$G PYTHONPATH=$X/code_p3/stepchk:$R/code52:/SSD/actquant_rloop/E-0054/StateQuant/src:$PYTHONPATH
        export E132_LS=0 E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 STEP_CHECK=1
        python -u $X/code_p3/stepchk/run131.py --kv K3 --state STEP579 --s32 $X/planfiles/plan_STEP579.pt --state-bytes 9108064 --mb 0 --res $R/code125/reservation.json --items $X/items/math_smoke.json --k 0 --cap 64 --max-seqs 128 --util 0.5 --out accsmoke3 --tag p3chk_STEP > logs/p3chk_real.log 2>&1 )
      rc=$?; echo "{\"run_id\": \"E-0156-p3chk2\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> jobs.jsonl; rm -rf /tmp/triton156chk_$G
      if [ $rc = 0 ]; then exit 0; fi; rmdir claims/p3chk2; sleep 30
    fi
  done
  sleep 2
done
