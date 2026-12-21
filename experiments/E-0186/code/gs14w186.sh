#!/bin/bash
# gs14w186.sh GPU TAG "<python args>" : one E-0186 job on gs14 GPU in container aqrl_e186 (refuses a GPU showing >= 100 MiB), blocking;
# log /work/logs/TAG.log; afterwards copies /work/out/* and the log back to the cluster E-0186/data (small jsonl files only).
G=$1; TAG=$2; ARGS=$3; S="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14"; X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0186
u=$($S "nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits" | tr -d ' '); [ "$u" -lt 100 ] || { echo "GPU $G busy ($u MiB)"; exit 3; }
$S "docker exec aqrl_e186 bash -c 'mkdir -p /work/logs /work/out && cd /work/code && CUDA_VISIBLE_DEVICES=$G USE_HUB_KERNELS=NO ${XENV:-} E186_MODELS=/models python -u run186.py $ARGS > /work/logs/$TAG.log 2>&1'"; rc=$?
mkdir -p $X/data/logs; ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14 "cd /SSD/actquant_rloop/e186/work && tar cf - out logs/$TAG.log" | tar xf - -C $X/data
echo "rc $rc"; exit $rc
