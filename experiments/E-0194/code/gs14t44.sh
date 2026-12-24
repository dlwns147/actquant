#!/bin/bash
# gs14t44.sh GPU K...: step 44 taps (tap194a.py, texts s44_K.json) on one gs14 GPU (container aqrl_e187, ours), result E-0194/a44_qK.npz copied back. Refuses a busy GPU
G=$1; shift; F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -n -F $F gs02-gs14"; R=/SSD/actquant_rloop/e185/assets; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; rc=0
for k in "$@"; do $S "docker exec aqrl_e187 bash -c 'u=\$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ \$u -lt 100 ] || { echo GPU $G busy \$u; exit 3; }; cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && source code/env187.sh; export CUDA_VISIBLE_DEVICES=$G PYTHONDONTWRITEBYTECODE=1 LAWS=\"U2 U3 U4 U6 U8 E77 S77\"; bash /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/run194ta.sh a44_q$k s44_$k a 0 8 2'"; r=$?
 [ $r = 0 ] && scp -q -F $F gs02-gs14:$R/E-0194/a44_q$k.npz $D/E-0194/ || rc=1; echo "part $k rc $r"; done; exit $rc
