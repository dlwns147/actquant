#!/bin/bash
# usage: p32smoke.sh <gpu> <nseq> <widths> <out>
G=$1; X=/SSD/actquant_rloop/E-0128; source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; cd $X || exit 1
export CUDA_VISIBLE_DEVICES=$G; U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy"; exit 3; }
python -u code/p32_res.py p32/$4 $2 $3 p32/g2.pt
