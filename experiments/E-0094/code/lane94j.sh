#!/bin/bash
# E-0094 exec_3 step 3 lane (GPU 6): usage lane94j.sh <run_id> check|marg <gpu>
#  check: j94 --mode check on 2 docs at layer 30 -> results/smoke/j_check/ ; marg: j94 marginals, 16 docs, layers 0:36 -> results/jmarg/
RID=$1; MODE=$2; G=$3
E94=/SSD/actquant_rloop/work/rloop/experiments/E-0094; E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; R=$E94/results; LK=$R/logs
busy() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1)" && return 0
         [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -ge 1024 ]; }
busy $G && { echo "lane: GPU $G busy"; exit 4; }
mkdir $LK/gpu$G.lock 2>/dev/null || { echo "lane: GPU $G locked"; exit 4; }
trap "rmdir $LK/gpu$G.lock" EXIT
export CUDA_VISIBLE_DEVICES=$G; echo "lane $RID: GPU $G at $(date -Is)"
source $E93/code/env.sh; export PYTHONPATH=$E94/code:$PYTHONPATH; cd $TF5
if [ "$MODE" = check ]; then
  timeout 1500 python -u $E94/code/j94.py --mode check --ndoc 2 --layers 30:31 --out $R/smoke/j_check
else
  timeout 36000 python -u $E94/code/j94.py --mode marg --ndoc 16 --layers 0:36 --out $R/jmarg
fi
