#!/bin/bash
# gs14s2.sh GPU K...: run194be8.sh F1u2 parts one after another on one gs14 GPU (container aqrl_e187, ours); refuses a busy GPU; copies back
G=$1; shift; F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -n -F $F gs02-gs14"; R=/SSD/actquant_rloop/e185/assets; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; rc=0
for k in "$@"; do $S "docker exec aqrl_e187 bash -c 'u=\$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ \$u -lt 100 ] || { echo GPU $G busy \$u; exit 3; }; cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && source code/env187.sh; export CUDA_VISIBLE_DEVICES=$G PYTHONDONTWRITEBYTECODE=1; bash /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/run194be8.sh F1u2 $k'"; r=$?
 $S "cd $R && tar cf - E-0191/logs/bF1u2_$k.log \$(ls E-0194/b/F1u2_$k.jsonl* 2>/dev/null)" | tar xf - -C $D --skip-old-files; [ $r = 0 ] || rc=1; echo "part $k rc $r"; done; exit $rc
