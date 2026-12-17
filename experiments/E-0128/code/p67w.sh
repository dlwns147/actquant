#!/bin/bash
# E-0128 p67 worker (gs15 aqrl_main). usage: p67w.sh <gpu> [nostart]. LONG windows (p67corpus.py: 8192 tokens = 1536 prompt + 6656 scored gen, 32 windows per sub-batch b0..b3), W4 model, K3 KV,
# plans = p64/urun (B2 + H_<j>_<h>_<w>), heads from p67/heads.json (64 top-|z| + 32 random) x widths {3,8} = 193 cells. Per-token jsd saved (--keep) so segments are cut in the analysis.
# Steps (claim p67/claim/<n>, done p67/done/<n>): teach_s<S>_b<h>, smoke, c_s<S>_b<h>_k<i>. Order: s128 b0, s32 b0, s128 b1..b3. A step starts only if the GPU has < 100 MiB used (checked twice 40 s apart before the first).
G=$1; X=/SSD/actquant_rloop/E-0128; W4=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; cd $X || exit 1; mkdir -p p67/done p67/claim p67/shards logs; JL=$X/jobs_gs15.jsonl
export TRITON_CACHE_DIR=/tmp/triton67_$G; source code/env128g.sh; export PYTHONPATH=$X/code52:$PYTHONPATH; export CUDA_VISIBLE_DEVICES=$G
[ -e p67/shards/k0.txt ] || python3 - <<'PY'
import json
H = json.load(open('p67/heads.json')); hs = H['top64'] + H['rand32']
L = ['B2'] + [f'H_{h // 32}_{h % 32}_{w}' for w in (3, 8) for h in hs]
for i in range(0, len(L), 48): open(f'p67/shards/k{i // 48}.txt', 'w').write('\n'.join(L[i:i + 48]) + '\n')
print(len(L), 'cells')
PY
gpu_free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ]; }
if [ "$2" != skipcheck ]; then gpu_free || { echo "GPU $G busy"; exit 3; }; sleep 40; gpu_free || { echo "GPU $G busy (2nd)"; exit 3; }; fi
run() { N=$1; shift; [ -e p67/done/$N ] && return 0; mkdir p67/claim/$N 2>/dev/null || return 0
  gpu_free || { echo "GPU $G busy before $N"; rmdir p67/claim/$N; exit 3; }
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p67-$N\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
  ( "$@" ) > logs/E-0128-p67-$N.log 2>&1; rc=$?
  echo "{\"run_id\": \"E-0128-p67-$N\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
  if [ $rc -eq 0 ]; then touch p67/done/$N; else echo "step $N failed rc $rc"; tail -n 40 logs/E-0128-p67-$N.log; rmdir p67/claim/$N; exit 1; fi; }
COM="--traces p67/traces_L8k.json --items p67/items_L8k.json"
teach() { S=$1; B=$2; python -u code/strided128_p44.py $COM --sub p67/sub_b$B.json --cells A0:0 --model $W4 --dump-teacher p67/teacher_s${S}_b$B.pt --strides $S --out p67/tmp_teacher_s${S}_b$B; }
cells() { S=$1; B=$2; LF=$3; OD=$4; CELLS=$(sed 's#.*#PLAN=p64/urun=&:1000#' $LF | paste -sd,)
  python -u code52/strided128_p44.py $COM --sub p67/sub_b$B.json --teacher-file p67/teacher_s${S}_b$B.pt --model $W4 --strides $S --keep --out $OD --cells "$CELLS"; }
waitfor() { while [ ! -e p67/done/$1 ]; do sleep 20; done; }
smoke() { printf 'B2\nH_0_0_3\nH_0_0_8\n' > p67/smoke.txt; cells 128 0 p67/smoke.txt p67/cells_smoke; }
run teach_s128_b0 teach 128 0; waitfor teach_s128_b0
run smoke smoke; waitfor smoke
[ "$2" = nostart ] && { echo "smoke done, nostart"; exit 0; }
for SB in "128 0" "32 0" "128 1" "128 2" "128 3"; do set -- $SB; S=$1; B=$2
  run teach_s${S}_b$B teach $S $B; waitfor teach_s${S}_b$B
  for f in p67/shards/k*.txt; do k=$(basename $f .txt); run c_s${S}_b${B}_$k cells $S $B $f p67/cells_s${S}_b$B; done
done
echo "worker $G finished"
