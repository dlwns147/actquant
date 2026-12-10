#!/bin/bash
# E-0094 exec_4 lanes (Q-035: proceed if the ranking guard passed). usage: lane94f.sh <run_id> score|tiermarg <gpu>
#  score   : guard.json PASS -> score94b.py (claims, layers 0:36) -> results/scores/
#  tiermarg: tier94 (non-weight peak) -> results/tiers/tier94.json, then j94 marginals (16 docs, 36 layers) -> results/jmarg/
# GPU must be empty (no compute process, < 1 GiB) + mkdir lock.
RID=$1; MODE=$2; G=$3
E94=/SSD/actquant_rloop/work/rloop/experiments/E-0094; E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; R=$E94/results; LK=$R/logs
busy() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1)" && return 0
         [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -ge 1024 ]; }
python3 -c "import json,sys; sys.exit(0 if json.load(open('$R/smoke/guard/guard.json'))['summary']['PASS'] else 1)" || { echo "lane: guard not PASS"; exit 3; }
busy $G && { echo "lane: GPU $G busy"; exit 4; }
mkdir $LK/gpu$G.lock 2>/dev/null || { echo "lane: GPU $G locked"; exit 4; }
trap "rmdir $LK/gpu$G.lock" EXIT
export CUDA_VISIBLE_DEVICES=$G; echo "lane $RID: GPU $G at $(date -Is)"
source $E93/code/env.sh; export PYTHONPATH=$E94/code:$PYTHONPATH; cd $TF5
if [ "$MODE" = score ]; then
  timeout 72000 python -u $E94/code/score94b.py --traces $R/calib/traces.jsonl --layers 0:36 --out $R/scores
else
  mkdir -p $R/tiers; timeout 3600 python -u $E94/code/tier94.py --out $R/tiers/tier94.json; rt=$?
  echo "lane: tier94 rc $rt $(date -Is)"
  timeout 36000 python -u $E94/code/j94.py --mode marg --ndoc 16 --layers 0:36 --out $R/jmarg; rm=$?
  echo "lane: j94 rc $rm"; [ $rt = 0 ] && exit $rm || exit $rt
fi
