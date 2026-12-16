#!/bin/bash
# E-0128 p52 step 2 (aqrl_main): calib152.py (calib119 + width 3, same seed-0 WikiText-2 sample) -> p52/calib152.pt -> results-style npz. usage: p52calib.sh <gpu>
G=$1; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; mkdir -p p52 logs
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy"; exit 3; }
source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; export CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=/tmp/triton52_$G
python -u code/calib152.py --model $W16 --out p52/calib152.pt || exit 1
python - <<'P'
import torch, numpy as np
o = torch.load('p52/calib152.pt', weights_only=False)
np.savez('p52/calib152.npz', cost=o['cost'].double().numpy(), widths=np.array(o['widths']), H=np.array(o['H']), names=np.array(o['names']))
print(o['cost'].shape, o['widths'])
P
touch p52/calib.done
