#!/bin/bash
# E-0094 exec_2 lanes (engine93sp3 fake rule). usage: lane94d.sh <run_id> main|score <gpu>
#  main : check94b smoke (M 300) -> registered check (M 4096) -> scorer smoke (2 traces, layer 35) -> if PASS: scorer (claims)
#  score: wait for the check summary (exit 3 if FAILED) -> scorer (claims, layers 0:36)
# The GPU is the PI-assigned one; it must be empty (no compute process, < 1 GiB) and not locked (mkdir lock).
RID=$1; MODE=$2; G=$3
E94=/SSD/actquant_rloop/work/rloop/experiments/E-0094; E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; J=$E94/jobs.jsonl; R=$E94/results; LK=$R/logs
CK=$R/smoke/check_b/check.json
checkstate() { python3 -c "import json; d=json.load(open('$CK')); s=d.get('summary'); print('none' if s is None else ('pass' if s['PASS'] else 'fail'))" 2>/dev/null || echo none; }
busy() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1)" && return 0
         [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -ge 1024 ]; }
if [ "$MODE" = score ]; then
  while :; do st=$(checkstate); [ "$st" = pass ] && break; [ "$st" = fail ] && { echo "lane: check FAILED, not scoring"; exit 3; }; sleep 120; done
fi
busy $G && { echo "lane: GPU $G busy"; exit 4; }
mkdir $LK/gpu$G.lock 2>/dev/null || { echo "lane: GPU $G locked"; exit 4; }
trap "rmdir $LK/gpu$G.lock" EXIT
export CUDA_VISIBLE_DEVICES=$G; echo "lane $RID: GPU $G at $(date -Is)"
source $E93/code/env.sh; export PYTHONPATH=$E94/code:$PYTHONPATH; cd $TF5
if [ "$MODE" = main ]; then
  timeout 1200 python -u $E94/code/check94b.py --traces $R/calib/traces.jsonl --out $R/smoke/check_b_smoke --M 300 || { echo "lane: check smoke FAILED (rc)"; exit 1; }
  echo "lane: check smoke done $(date -Is)"
  timeout 5400 python -u $E94/code/check94b.py --traces $R/calib/traces.jsonl --out $R/smoke/check_b --M 4096 || { echo "lane: check FAILED (rc)"; exit 1; }
  echo "lane: check done $(date -Is) state $(checkstate)"
  timeout 1800 python -u $E94/code/score94b.py --traces $R/calib/traces.jsonl --layers 35:36 --ntr 2 --out $R/smoke/score_b || { echo "lane: score smoke FAILED"; exit 1; }
  echo "lane: score smoke done $(date -Is)"
  [ "$(checkstate)" = pass ] || { echo "lane: check did not pass; stop before scoring"; exit 2; }
fi
timeout 72000 python -u $E94/code/score94b.py --traces $R/calib/traces.jsonl --layers 0:36 --out $R/scores
