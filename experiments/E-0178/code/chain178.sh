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
  [ $rc = 0 ] || { log "FAILED $rid (logs/$lg.log) -> chain stops"; exit 6; }
}
log "chain178 started, waiting for GPU 0"
CAPS=$(date +%s)
step E-0178-p4-cap-t0 cap_t0 bash $R/code/cap178.sh 0 "--val --dump-w"
CAPWALL=$(( $(date +%s) - CAPS )); log "capture t0 wall incl. wait $CAPWALL s (see log START/EXIT for the true value)"
CAPWALL=$(awk '/^START/{s=$2} /^EXIT/{e=$2} END{print e-s}' logs/cap_t0.log)
step E-0178-p4-smoke smoke178 bash $R/code/smoke178.sh
[ "$(grep -c 'SELFTEST PASS' logs/smoke178.log)" = 2 ] || { log "ORACLE QUALIFICATION FAILED (stop-if): logs/smoke178.log"; exit 7; }
step E-0178-p4-b2-selftest b2_selftest bash -c "source /SSD/actquant_rloop/E-0128/code/env128g.sh; export TRITON_CACHE_DIR=$R/triton_b2; python -u $R/code/b2probe178.py --traces 0 --T 400 --selftest --hf 256 --out $R/out/b2_selftest"
python3 - <<'PY' >> logs/chain178.log 2>&1 || { log "B2 teacher gate failed (top-1 < 0.9 or no HF line)"; exit 7; }
import re,sys; t=open('/SSD/actquant_rloop/E-0178/logs/b2_selftest.log').read(); m=re.search(r'top-1 agreement ([\d.]+)',t); print('B2 HF top-1',m and m.group(1)); sys.exit(0 if m and float(m.group(1))>=0.9 else 1)
PY
python3 $R/code/proj178.py $R $CAPWALL >> logs/chain178.log 2>&1 || { log "reprojection failed"; exit 8; }
PL=$(python3 -c "import json;print(round(json.load(open('$R/out/proj178.json'))['plan'],2))"); log "projected plan $PL GPU-h (cap 64; 48 allotted in brief)"
python3 -c "import sys;sys.exit(0 if $PL<=64 else 1)" || { log "PROJECTION OVER BUDGET ($PL > 64) -> stop before calibration"; exit 9; }
for k in 0 1 2 3 4 5; do step E-0178-p4-cal-t$k cal_t$k bash $R/code/cal178.sh "$k"; done
step E-0178-p4-b2-cal b2_cal bash -c "source /SSD/actquant_rloop/E-0128/code/env128g.sh; export TRITON_CACHE_DIR=$R/triton_b2; python -u $R/code/b2probe178.py --traces 0,1,2,3,4,5 --out $R/out/b2cal"
python3 $R/code/aggS178.py $R/S178_cal.json $R/out/b2cal 0,1,2,3,4,5 || exit 10
source /SSD/actquant_rloop/E-0128/code/env128g.sh; export PYTHONPATH=/SSD/actquant_rloop/E-0172/code:$PYTHONPATH
python3 -I $R/code/dp178.py --rep $R/rep --split $R/split178.json --out $R/alloc --S $R/S178_cal.json > logs/dp178.log 2>&1 || { log "dp178 failed"; exit 11; }
sha256sum $R/alloc/alloc178.json $R/alloc/*.pt >> logs/chain178.log; log "ALLOCATIONS FROZEN (alloc178.json sha above); held-out replay starts now"
for k in 6 7 8 9 10 11; do step E-0178-p4-cal-t$k cal_t$k bash $R/code/cal178.sh "$k"; done
step E-0178-p4-b2-held b2_held bash -c "source /SSD/actquant_rloop/E-0128/code/env128g.sh; export TRITON_CACHE_DIR=$R/triton_b2; python -u $R/code/b2probe178.py --traces 6,7,8,9,10,11 --out $R/out/b2held"
python3 $R/code/aggS178.py $R/S178_held.json $R/out/b2held 6,7,8,9,10,11 || exit 10
python3 -I $R/code/heldcheck178.py --rep $R/rep --split $R/split178.json --alloc $R/alloc/alloc178.json --out $R/heldcheck --S $R/S178_held.json --costfit $R/alloc/cost_fit.npz > logs/heldcheck178.log 2>&1 || { log "heldcheck failed"; exit 12; }
log "chain done"
