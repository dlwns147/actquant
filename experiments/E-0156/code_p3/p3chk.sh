#!/bin/bash
# E-0156 p3 step 2 checks. Waits for ANY gs15 GPU that shows < 100 MiB three times 20 s apart (as the scored workers do), claims it, then runs
#  (1) test_step.py: STEP plan codec in the engine vs statequant.step_quant.fit on synthetic states, (2) one engine run of the STEP579 plan on the 2 smoke MATH items, cap 64,
#  with STEP_CHECK=1 (real prompt-end states). Logs logs/p3chk_synth.log, logs/p3chk_real.log. Stamps in jobs.jsonl.
X=/SSD/actquant_rloop/E-0156; R=/SSD/actquant_rloop/E-0128; cd $X
while true; do
  for G in 3 4 7 2 1 0 5 6; do
    ok=1
    for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ] || { ok=0; break; }; sleep 20; done
    if [ $ok = 1 ] && mkdir claims/p3chk 2>/dev/null; then
      s=$(date +%s); echo "{\"run_id\": \"E-0156-p3chk\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> jobs.jsonl
      ( source $R/code125/env128a.sh; export CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=/tmp/triton156chk_$G PYTHONPATH=$X/code_p3/stepchk:$R/code52:/SSD/actquant_rloop/E-0054/StateQuant/src:$PYTHONPATH
        python code_p3/test_step.py > logs/p3chk_synth.log 2>&1
        export E132_LS=0 E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 STEP_CHECK=1
        python -u $R/code52/run131.py --kv K3 --state STEP579 --s32 $X/planfiles/plan_STEP579.pt --state-bytes 9108064 --mb 0 --res $R/code125/reservation.json --items $X/items/math_smoke.json --k 0 --cap 64 --max-seqs 128 --util 0.5 --out accsmoke3 --tag p3chk_STEP > logs/p3chk_real.log 2>&1 )
      rc=$?; echo "{\"run_id\": \"E-0156-p3chk\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> jobs.jsonl; rm -rf /tmp/triton156chk_$G; exit 0
    fi
  done
  sleep 30
done
