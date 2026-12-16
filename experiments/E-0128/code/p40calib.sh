#!/bin/bash
# E-0128 p40 (c): corpora + two Eq. 8 calibrations (calib119.py, only --corpus differs). usage (aqrl_main): p40calib.sh <gpu>
G=$1; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; mkdir -p p40 logs
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy"; exit 3; }
source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; export CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=/tmp/triton40_$G
python code/p40_corpus.py > logs/E-0128-p40-corpus.log 2>&1 || exit 1
for c in wikis1 mathall; do python -u code/calib119.py --model $W16 --corpus p40/calib_${c}_ids.pt --out p40/calib_$c.pt > logs/E-0128-p40-calib_$c.log 2>&1 || exit 1; done
touch p40/calib.done
