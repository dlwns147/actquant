#!/bin/bash
cd /SSD/actquant_rloop/E-0169/p1; source /SSD/actquant_rloop/E-0168/code/env168e.sh
export PYTHONPATH=/SSD/actquant_rloop/E-0169/p1:$PYTHONPATH CUDA_VISIBLE_DEVICES=7 E98T_MARGIN=4 E126_S=1 E126_AUTO=/SSD/actquant_rloop/E-0168/eng/auto159.json:auto_max E93_MF=256
export E168_PLAN=/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt
s=$(date +%s)
E126_BP=1 E169_CHUNK=0 python3 -u run169.py --row K3P --task math --seed 169000 --out tp --items /SSD/actquant_rloop/E-0168/items/tp_mix512.json --n 256 --cap 16384 --name whole --no-rows --window 600 > tp_whole.log 2>&1; echo whole rc=$?
E126_BP=0 E169_CHUNK=128 python3 -u run169.py --row K3P --task math --seed 169000 --out tp --items /SSD/actquant_rloop/E-0168/items/tp_mix512.json --n 256 --cap 16384 --name chunk --no-rows --window 600 > tp_chunk.log 2>&1; echo chunk rc=$?
echo "{\"run_id\": \"E-0169-p1-chunktp\", \"status\": \"done\", \"start\": $s, \"end\": $(date +%s)}" >> jobs_end.jsonl
