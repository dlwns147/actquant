#!/bin/bash
# E-0128 p47 stage B (gs15 aqrl_main). usage: p47b.sh <gpu> <slot 0-3>. Waits for the 12 state shards + 4 KV shards; slot 0 builds costs + plans (CPU); GPU steps: slot0 whole-plan cells stride 128, slot1 stride-1 teacher + whole cells, then accuracy seeds 6-9 one arm per GPU:
# slot0 AQ82s, slot1 AQJ72s, slot2 AQJ82s, slot3 AQJ93s (one tag per call; p12acc.sh exits 1 after success so wrap with ; true).
G=$1; SL=$2; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; JL=$X/jobs_gs15.jsonl
export TRITON_CACHE_DIR=/tmp/triton47b_$G
gpu_free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ]; }
step() { N=$1; NG=$2; shift 2; [ -e p47/done/$N ] && return 0
  [ "$NG" = 1 ] && { for i in $(seq 12); do gpu_free && break; sleep 10; done; gpu_free || { echo "GPU $G busy before $N"; exit 3; }; }
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p47-$N\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
  ( "$@" ) > logs/E-0128-p47-$N.log 2>&1; rc=$?
  echo "{\"run_id\": \"E-0128-p47-$N\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
  [ $rc -eq 0 ] && touch p47/done/$N || { echo "step $N failed rc $rc"; exit 1; }; }
post() { source code/env128g.sh; python3 code/mkwin24.py p47/cells p47/traces_wt2.json p9/uplans/units.json p47/units && python3 code/mkcosts9.py p47/units_win.npz p9/uplans/units.json p47/costs9.npz && python3 - <<'P'
import numpy as np
z = np.load('p47/costs9.npz'); np.savez('p47/costs_p47.npz', jsd_a=z['st'][0], jsd_se_a=z['st_se'][0], nvalid_a=z['n_valid'])
P
}
mkplan() { source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; rm -rf p47/mk; cp -r p46/mk p47/mk; cp code/mkp44.py code/mkp46.py p47/mk/code/
  ( cd p47/mk && python3 code/mkp44.py $X/p47/costs_p47.npz $X/p47/plans_s && python3 code/mkp46.py $X/p47/costs_p47.npz $X/p47/costs9.npz $X/p47/plans_j ) || return 1
  mkdir -p p47/conv; cp p47/plans_s/bits_AQ.npy p47/conv/bits_AQ82s.npy; for t in 72 82 93; do cp p47/plans_j/bits_AQJ$t.npy p47/conv/bits_AQJ${t}s.npy; done
  python3 p12/conv_p12.py p47/conv && python3 code/p47plans.py; }
whole128() { source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G; CELLS=$(python3 -c "import json;print(','.join(f'PLAN=p47/addr={t}:1000' for t in json.load(open('p47/addr/runs.json'))))")
  python -u code/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p47/teacher_wt2.pt --model $W16 --strides 128 --keep --out p47/cells_whole --cells "$CELLS"; }
t1() { source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G; python -u code/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --cells A0:0 --model $W16 --dump-teacher p47/teacher_wt2_s1.pt --strides 1 --out p47/tmp_teacher_s1; }
whole1() { source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G; CELLS=$(python3 -c "import json;print('PLAN=p9/urun=U_base:1000,'+','.join(f'PLAN=p47/addr={t}:1000' for t in json.load(open('p47/addr/runs.json'))))")
  python -u code/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p47/teacher_wt2_s1.pt --model $W16 --strides 1 --keep --out p47/cells_whole_s1 --cells "$CELLS"; }
for N in u_s00 u_s01 u_s02 u_s03 u_s04 u_s05 u_s06 u_s07 u_s08 u_s09 u_s10 u_s11 kv0 kv1 kv2 kv3; do while [ ! -e p47/done/$N ]; do sleep 20; done; done
if [ $SL = 0 ]; then step post 0 post; step mkplan 0 mkplan; fi
while [ ! -e p47/done/mkplan ]; do sleep 10; done
[ $SL = 0 ] && step whole128 1 whole128
if [ $SL = 1 ]; then step t1 1 t1; step whole1 1 whole1; fi
TAG=$(echo P47AQ82s P47AQJ72s P47AQJ82s P47AQJ93s | cut -d' ' -f$((SL + 1)))
echo "{\"run_id\": \"E-0128-$TAG\", \"exp\": \"E-0128\", \"event\": \"launch\", \"status\": \"running\", \"t\": $(date +%s), \"where\": \"gs15 GPU $G (code/p39run.sh via p47b.sh)\", \"note\": \"$TAG seeds 6-9, 480 rows\"}" >> $JL
bash code/p39run.sh $G $TAG; true
echo "{\"run_id\": \"E-0128-$TAG\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"where\": \"gs15 GPU $G\"}" >> $JL
