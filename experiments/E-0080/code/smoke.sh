#!/bin/bash
# Smoke on the assigned GPUs (1, 2, 6): 8K context, B = 16, plus a 40-step parity of the progressive arm -> results/smoke.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0080; source code/env.sh
S=results/smoke/raw2; mkdir -p $S
CUDA_VISIBLE_DEVICES=6 timeout 400 python code/mem80.py --kv prog --batch 16 --ctx 8192 --out $S > results/smoke/mprog.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 timeout 400 bash -c "python code/mem80.py --kv 4 --batch 16 --ctx 8192 --out $S; python code/mem80.py --kv 2 --batch 16 --ctx 8192 --out $S" > results/smoke/m42.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 timeout 400 python code/parity80.py --steps 40 --kv prog --out $S > results/smoke/p.log 2>&1 &
wait
python code/finalize80.py --raw $S --dest results/smoke
