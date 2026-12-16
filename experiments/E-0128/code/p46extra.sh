#!/bin/bash
# E-0128 p46 extra whole-plan cells (state-only: KV width 16 + state plan) for the KV vs state scaling check. usage: p46extra.sh <gpu>
G=$1; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; export TRITON_CACHE_DIR=/tmp/triton46_$G
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy"; exit 3; }
source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh
python3 - <<'PY'
import json, shutil
R = json.load(open('p46/addr/runs.json')); json.dump(dict(W=[[[16, 16] for _ in range(4)] for _ in range(8)], avg=16.0, note='W16'), open('p46/addr/kv_W16.json', 'w'))
for t in ('DG82', 'D93', 'D82'):
    r = dict(R['W_' + t]); r['kvplan'] = 'kv_W16.json'; r['state'] = 'S46' + t; R['S_' + t] = r
json.dump({k: R[k] for k in ('S_DG82', 'S_D93', 'S_D82')}, open('p46/addr/runs_s.json', 'w'))
shutil.copy('p46/addr/runs.json', 'p46/addr/runs_w.json'); json.dump({k: R[k] for k in R}, open('p46/addr/runs.json', 'w'), indent=1)
PY
source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G
python -u code/strided128_p44.py --traces p44/traces_wt2.json --items p44/items_wt2.json --teacher-file p44/teacher_wt2.pt --model $W16 --strides 128 --keep --out p46/cells_whole --cells PLAN=p46/addr=S_DG82:1000,PLAN=p46/addr=S_D93:1000,PLAN=p46/addr=S_D82:1000 > logs/E-0128-p46-extra.log 2>&1; echo rc $?
