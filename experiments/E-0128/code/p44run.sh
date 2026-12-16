#!/bin/bash
# E-0128 p44 chain (gs15 aqrl_main). usage: p44run.sh <gpu>. corpus(CPU) -> teacher -> 12 unit shards -> post(CPU) -> plan AQ82 (mkp44) -> conv -> screen S44AQ (8 items x seed 0) -> accuracy job P44AQ6 (seeds 6-9, 480 rows).
# Every GPU step starts only if the GPU has < 100 MiB used. Resumable: done markers in p44/done.
G=$1; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; mkdir -p p44/done logs p44/cells; JL=$X/jobs_gs15.jsonl
export TRITON_CACHE_DIR=/tmp/triton44_$G
gpu_free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ]; }
step() { # step <name> <needs_gpu 0|1> <cmd...>
  N=$1; NG=$2; shift 2; [ -e p44/done/$N ] && return 0
  [ "$NG" = 1 ] && { gpu_free || { echo "GPU $G busy before $N"; exit 3; }; }
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p44-$N\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
  ( "$@" ) > logs/E-0128-p44-$N.log 2>&1; rc=$?
  echo "{\"run_id\": \"E-0128-p44-$N\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
  [ $rc -eq 0 ] && touch p44/done/$N || { echo "step $N failed rc $rc"; exit 1; }
}
corpus() { source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; python3 code/p44_corpus.py; }
teacher() { source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G; python -u code/strided128_p44.py --traces p44/traces_wt2.json --items p44/items_wt2.json --cells A0:0 --model $W16 --dump-teacher p44/teacher_wt2.pt --strides 128 --out p44/tmp_teacher; }
units() { S=$1; source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G; CELLS=$(sed s#.*#PLAN=p9/urun=\&:1000# p34/shards/$S.txt | paste -sd,)
  python -u code/strided128_p44.py --traces p44/traces_wt2.json --items p44/items_wt2.json --teacher-file p44/teacher_wt2.pt --model $W16 --strides 128 --keep --out p44/cells --cells "$CELLS"; }
post() { source code/env128g.sh
  python3 code/mkwin24.py p44/cells p44/traces_wt2.json p9/uplans/units.json p44/units_a && python3 code/mkcosts9.py p44/units_a_win.npz p9/uplans/units.json p44/costs9_a.npz && python3 - <<'P'
import numpy as np
z = np.load('p44/costs9_a.npz'); np.savez('p44/costs_p44.npz', jsd_a=z['st'][0], jsd_se_a=z['st_se'][0], nvalid_a=z['n_valid'])
print({k: v.shape for k, v in np.load('p44/costs_p44.npz').items()})
P
}
mkplan() { source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; rm -rf p44/mk; cp -r p43/mk p44/mk; rm -f p44/mk/results/p43; ln -s $X/p44 p44/mk/results/p44; cp code/mkp44.py p44/mk/code/; cp p44/costs_p44.npz p44/mk/results/p44/ 2>/dev/null
  ( cd p44/mk && python3 code/mkp44.py $X/p44/costs_p44.npz $X/p44/plans ) && mkdir -p p44/conv && cp p44/plans/bits_AQ.npy p44/conv/bits_P44AQ.npy && python3 p12/conv_p12.py p44/conv && cp p44/conv/plan_P44AQ.pt p44/plans/
  python3 - <<'P'
import json
c = json.load(open('/SSD/actquant_rloop/E-0128/p44/plans/check44.json')); sb = c['AQ']['state_bytes']; a = f"K3 P44AQ /SSD/actquant_rloop/E-0128/p44/plans/plan_P44AQ.pt {sb} -"
open('/SSD/actquant_rloop/E-0128/p12/accjobs.txt', 'a').write(f"S44AQ|J|{a}|0\nP44AQ6|J|{a}|6,7,8,9\n"); print(a)
P
}
screen() { ITEMS=screen8_p35.json bash p12/p12acc.sh $G S44AQ; }
acc() { bash code/p39run.sh $G P44AQ6; }
step corpus 0 corpus; step teacher 1 teacher
for S in $(ls p34/shards | sed s/.txt//); do step u_$S 1 units $S; done
step post 0 post; step mkplan 0 mkplan; step screen 1 screen
echo "{\"run_id\": \"E-0128-P44AQ6\", \"exp\": \"E-0128\", \"event\": \"launch\", \"status\": \"running\", \"t\": $(date +%s), \"where\": \"gs15 GPU $G (code/p39run.sh via p44run.sh)\", \"note\": \"AQ82 seeds 6-9, 480 rows\"}" >> $JL
step acc 1 acc
