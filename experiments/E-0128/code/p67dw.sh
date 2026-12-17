#!/bin/bash
# E-0128 p67 DIRECT-divergence worker (gs15 aqrl_main). usage: p67dw.sh <gpu>. Teacher = B2's own top-128+tail dump (same forward setup), cells scored as JSD(B2, cell) (no A0 teacher).
# Waits (does not touch the running p67w.sh workers) until all 30 main steps are claimed (teach x5 + cells x25), then needs the GPU < 100 MiB twice 40 s apart.
# Steps (claim p67/dclaim/<n>, done p67/ddone/<n>): dteach_L8k, dsmoke (B2,H_0_0_3,H_0_0_8; prints direct D/SE -> logs), dc_L8k_k0..k4, dteach_L2k, dc_L2k_k0..k4, then p67dana.py.
G=$1; X=/SSD/actquant_rloop/E-0128; W4=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; cd $X || exit 1; mkdir -p p67/ddone p67/dclaim logs; JL=$X/jobs_gs15.jsonl
export TRITON_CACHE_DIR=/tmp/triton67d_$G; source code/env128g.sh; export PYTHONPATH=$X/code52:$PYTHONPATH; export CUDA_VISIBLE_DEVICES=$G
gpu_free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ]; }
allclaimed() { n=0; for S in 128 32; do for B in 0 1 2 3; do [ $S = 32 ] && [ $B != 0 ] && continue; [ -d p67/claim/teach_s${S}_b$B ] && n=$((n+1)); for k in 0 1 2 3 4; do [ -d p67/claim/c_s${S}_b${B}_k$k ] && n=$((n+1)); done; done; done; [ $n -eq 30 ]; }
while ! allclaimed; do sleep 60; done
while ! gpu_free; do sleep 30; done; sleep 40; gpu_free || { echo "GPU $G busy (2nd)"; exit 3; }
run() { N=$1; shift; [ -e p67/ddone/$N ] && return 0; mkdir p67/dclaim/$N 2>/dev/null || return 0
  gpu_free || { echo "GPU $G busy before $N"; rmdir p67/dclaim/$N; exit 3; }
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p67d-$N\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
  ( "$@" ) > logs/E-0128-p67d-$N.log 2>&1; rc=$?
  echo "{\"run_id\": \"E-0128-p67d-$N\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
  if [ $rc -eq 0 ]; then touch p67/ddone/$N; else echo "step $N failed rc $rc"; tail -n 40 logs/E-0128-p67d-$N.log; rmdir p67/dclaim/$N; exit 1; fi; }
waitfor() { while [ ! -e p67/ddone/$1 ]; do sleep 20; done; }
L8="--traces p67/traces_L8k.json --items p67/items_L8k.json --sub p67/sub_b0.json"; L2="--traces p47/traces_wt2.json --items p47/items_wt2.json"
dteach() { A=$1; shift; python -u code52/strided128_p44.py "$@" --cells PLAN=p64/urun=B2:1000 --model $W4 --dump-teacher p67/dteacher_$A.pt --strides 128 --out p67/tmp_dteacher_$A; }
dcells() { A=$1; LF=$2; OD=$3; shift 3; CELLS=$(sed 's#.*#PLAN=p64/urun=&:1000#' $LF | paste -sd,)
  python -u code52/strided128_p44.py "$@" --teacher-file p67/dteacher_$A.pt --model $W4 --strides 128 --keep --out $OD --cells "$CELLS"; }
dsmoke() { printf 'B2\nH_0_0_3\nH_0_0_8\n' > p67/dsmoke.txt; dcells L8k p67/dsmoke.txt p67/dcells_smoke $L8; python3 code/p67dana.py smoke p67/dcells_smoke; }
run dteach_L8k dteach L8k $L8; waitfor dteach_L8k
run dsmoke dsmoke; waitfor dsmoke
for f in p67/shards/k*.txt; do k=$(basename $f .txt); run dc_L8k_$k dcells L8k $f p67/dcells_L8k_b0 $L8; done
run dteach_L2k dteach L2k $L2; waitfor dteach_L2k
for f in p67/shards/k*.txt; do k=$(basename $f .txt); run dc_L2k_$k dcells L2k $f p67/dcells_L2k $L2; done
for k in 0 1 2 3 4; do waitfor dc_L8k_k$k; waitfor dc_L2k_k$k; done
run dana python3 code/p67dana.py
echo "worker $G finished"
