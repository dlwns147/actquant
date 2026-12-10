#!/bin/bash
# E-0094 exec_1 lanes. usage: lane94c.sh <run_id> main|score
#  main : wait for an EMPTY GPU -> calib smoke (2 items, cap 256) -> step 1 calibration (48 items, 16K) -> step 2 exactness check +
#         timing -> scorer smoke (2 traces, layer 35) -> if the check PASSED: production scorer (claim mode, layers 0:36).
#  score: wait until the check PASSED (exit 3 if it FAILED), then wait for an EMPTY GPU -> production scorer (claim mode).
# EMPTY = no compute process and < 1 GiB used, at two checks 300 s apart, and no other E-0094 lane holds it (mkdir lock).
RID=$1; MODE=$2
E94=/SSD/actquant_rloop/work/rloop/experiments/E-0094; E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; J=$E94/jobs.jsonl; R=$E94/results; LK=$R/logs
busy() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1)" && return 0
         [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -ge 1024 ]; }
checkstate() { python3 -c "import json,sys; d=json.load(open('$R/smoke/check/check.json')); s=d.get('summary'); print('none' if s is None else ('pass' if s['PASS'] else 'fail'))" 2>/dev/null || echo none; }
if [ "$MODE" = score ]; then
  while :; do st=$(checkstate); [ "$st" = pass ] && break; [ "$st" = fail ] && { echo "lane: check FAILED, not scoring"; exit 3; }; sleep 300; done
fi
G=
while [ -z "$G" ]; do
  for g in 0 1 2 3 4 5 6 7; do
    busy $g && continue; [ -d $LK/gpu$g.lock ] && continue
    sleep 300; busy $g && continue
    mkdir $LK/gpu$g.lock 2>/dev/null || continue
    G=$g; break
  done
  [ -n "$G" ] || sleep 300
done
trap "rmdir $LK/gpu$G.lock" EXIT
export CUDA_VISIBLE_DEVICES=$G; echo "lane $RID: GPU $G free at $(date -Is)"
echo "{\"run_id\": \"$RID\", \"event\": \"gpu\", \"gpu_ids\": \"$G\", \"where\": \"local:gpu$G\", \"t\": $(date +%s)}" >> $J
source $E93/code/env.sh; export PYTHONPATH=$E94/code:$PYTHONPATH; cd $TF5
if [ "$MODE" = main ]; then
  timeout 900 python -u $E94/code/calib94.py --out $R/smoke/calib --n 2 --cap 256 --B 2 || { echo "lane: calib smoke FAILED"; exit 1; }
  echo "lane: calib smoke done $(date -Is)"
  [ -s $R/calib/traces.jsonl ] && [ -s $R/calib/summary.json ] || { timeout 10800 python -u $E94/code/calib94.py --out $R/calib || { echo "lane: calib FAILED"; exit 1; }; }
  echo "lane: calib done $(date -Is)"
  timeout 3600 python -u $E94/code/check94.py --traces $R/calib/traces.jsonl --out $R/smoke/check || { echo "lane: check FAILED (rc)"; exit 1; }
  echo "lane: check done $(date -Is) state $(checkstate)"
  timeout 1800 python -u $E94/code/score94.py --traces $R/calib/traces.jsonl --layers 35:36 --ntr 2 --out $R/smoke/score || { echo "lane: score smoke FAILED"; exit 1; }
  echo "lane: score smoke done $(date -Is)"
  [ "$(checkstate)" = pass ] || { echo "lane: check did not pass; stop before scoring"; exit 2; }
fi
timeout 57600 python -u $E94/code/score94.py --traces $R/calib/traces.jsonl --layers 0:36 --out $R/scores
