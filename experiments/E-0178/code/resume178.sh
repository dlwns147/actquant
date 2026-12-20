#!/bin/bash
# chain178.sh (gs15 aqrl_main, GPU 0): wait GPU 0 -> capture t0 -> smoke/oracle -> B2 selftest -> reprojection (stop if over) -> cal rep+B2 (traces 0-5) -> dp178 freeze -> held rep+B2 (6-11) -> heldcheck.
# Detached; STOP file ends it between steps. Log: $R/logs/chain178.log, events: $R/jobs_remote.jsonl
R=/SSD/actquant_rloop/E-0178; cd $R; mkdir -p logs out; J=$R/jobs_remote.jsonl; export CUDA_VISIBLE_DEVICES=0
log() { echo "$(date -Is) $*" | tee -a logs/chain178.log; }
gpumem() { nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
waitgpu() { n=0; while [ $n -lt 3 ]; do [ -e $R/STOP ] && exit 0; if [ "$(gpumem)" -lt 100 ]; then n=$((n+1)); else n=0; fi; sleep 20; done; sleep $((RANDOM % 30)); [ "$(gpumem)" -lt 100 ] || waitgpu; }
step() { # step <run_id> <logname> <cmd...>
  local rid=$1 lg=$2; shift 2; [ -e $R/STOP ] && { log "STOP"; exit 0; }; waitgpu
  local s=$(date +%s); echo "{\"run_id\": \"$rid\", \"event\": \"started\", \"t\": $s, \"gpu\": 0}" >> $J; log "start $rid"
  "$@" > logs/$lg.log 2>&1; local rc=$?
  echo "{\"run_id\": \"$rid\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $(date +%s), \"gpu\": 0}" >> $J; log "end $rid rc=$rc"
  [ $rc = 0 ] || { [ -n "$SOFT" ] && { log "soft fail $rid"; return 1; }; log "FAILED $rid (logs/$lg.log) -> chain stops"; exit 6; }
}
log "chain178 started, waiting for GPU 0"
CAPS=$(date +%s)
# resume178 (12-20 18:4x, PI): cal-t9 capture died in vLLM warm-up (illegal memory access at MML 10240; t0-t8 fine). Resume the held-out part from t9:
# t9 retried as is; on a second failure with CAP178_MML=11264 (a size that worked for t6; MML only sizes the block table, not the captured values). Then t10, t11, B2 held, heldcheck, 'chain done', then the PoC.
log "resume178 started (from held t9)"
SOFT=1 step E-0178-p5r-cal-t9 cal_t9r bash $R/code/cal178.sh 9 || { rm -f $R/cap/t9_*; ( export CAP178_MML=11264; step E-0178-p5r-cal-t9b cal_t9b bash $R/code/cal178.sh 9 ) || exit 6; }
for k in 10 11; do step E-0178-p5-cal-t$k cal_t$k bash $R/code/cal178.sh "$k"; done
step E-0178-p5-b2-held b2_held bash -c "source /SSD/actquant_rloop/E-0128/code/env128g.sh; export TRITON_CACHE_DIR=$R/triton_b2; python -u $R/code/b2probe178.py --traces 6,7,8,9,10,11 --out $R/out/b2held"
python3 $R/code/aggS178.py $R/S178_held.json $R/out/b2held 6,7,8,9,10,11 || exit 10
python3 -I $R/code/heldcheck178.py --rep $R/rep --split $R/split178.json --alloc $R/alloc/alloc178.json --out $R/heldcheck --S $R/S178_held.json --costfit $R/alloc/cost_fit.npz > logs/heldcheck178.log 2>&1 || { log "heldcheck failed"; exit 12; }
log "chain done"
bash $R/code/poc178.sh
