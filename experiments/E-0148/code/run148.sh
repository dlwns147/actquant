#!/bin/bash
# usage: run148.sh <gpu> <bits> ; refuses a GPU with a compute process
G=$1; B=$2; R=/SSD/actquant_rloop/E-0128; C=$(cd $(dirname $0); pwd); O=/SSD/actquant_rloop/work/rloop/experiments/E-0148/results/probes; SP=/tmp/claude-0/s/323661431863/scratchpad
UUID=$(nvidia-smi -i $G --query-gpu=uuid --format=csv,noheader)
nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$UUID" && { echo "GPU $G busy"; exit 3; }
export CUDA_VISIBLE_DEVICES=$G
source $R/code125/env128a.sh; export PYTHONPATH=$C:$R/code52:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton148_$G
export E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 E132_LS=0
cd /SSD/actquant_rloop/E-0132 && python -u $C/run148.py --bits $B --out $SP/cap148_b$B.pt > $SP/run148_b$B.log 2>&1
echo "rc=$?"
