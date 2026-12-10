#!/bin/bash
# E-0094 exec_3: tier probe on GPU <g> after the GPU's current E-0094 lane ends (waits for its lock to clear). usage lane94t.sh <run_id> <gpu>
RID=$1; G=$2
E94=/SSD/actquant_rloop/work/rloop/experiments/E-0094; E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; R=$E94/results; LK=$R/logs
busy() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1)" && return 0
         [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -ge 1024 ]; }
while [ -d $LK/gpu$G.lock ]; do sleep 60; done; sleep 30
busy $G && { echo "lane: GPU $G busy"; exit 4; }
mkdir $LK/gpu$G.lock 2>/dev/null || { echo "lane: GPU $G locked"; exit 4; }
trap "rmdir $LK/gpu$G.lock" EXIT
export CUDA_VISIBLE_DEVICES=$G; echo "lane $RID: GPU $G at $(date -Is)"
source $E93/code/env.sh; export PYTHONPATH=$E94/code:$PYTHONPATH; cd $TF5
mkdir -p $R/tiers; timeout 3600 python -u $E94/code/tier94.py --out $R/tiers/tier94.json
