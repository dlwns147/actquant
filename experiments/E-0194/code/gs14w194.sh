#!/bin/bash
# gs14w194.sh GPU "CMD in the container": one gs14 GPU, blocking; container aqrl_e187 (ours); refuses a busy GPU; copies E-0194/w and the logs w_* back
G=$1; C=$2; F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -n -F $F gs02-gs14"; R=/SSD/actquant_rloop/e185/assets; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop
$S "docker exec aqrl_e187 bash -c 'u=\$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ \$u -lt 100 ] || { echo GPU $G busy \$u; exit 3; }; cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && source code/env187.sh && export CUDA_VISIBLE_DEVICES=$G PYTHONDONTWRITEBYTECODE=1 && $C'"; rc=$?
$S "cd $R && tar cf - E-0194/w E-0191/logs/w_* 2>/dev/null" | tar xf - -C $D --skip-old-files; echo "gpu $G rc $rc"; exit $rc
