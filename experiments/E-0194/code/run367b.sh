#!/bin/bash
# run367.sh SEED [grid367.py args] (inside the container, one card; seeds 0 1 2 on three cards): step 367, grid367.py. Rows -> E-0194/b/g367_SEED.jsonl (resumable). Env as run173.sh plus StateQuant
set -u; A=/SSD/actquant_rloop; HQ=$A/E-0054/hybridquant; C=$(cd "$(dirname "$0")" && pwd); s=${1:?seed}; shift; mkdir -p $A/E-0194/b; nvidia-smi -L | head -1
export PYTHONPATH=$HQ/src:$A/E-0054/StateQuant/src HF_DATASETS_CACHE=$A/E-0191/hfds HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/triton_367_$s} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u $C/grid367b.py --seed $s "$@" && echo "g367_$s ok" || { echo "g367_$s FAIL"; exit 1; }
