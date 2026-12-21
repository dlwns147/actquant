#!/bin/bash
# kb187.sh GPU : kernel latency screen + kernel parity (kbench187.py) in aqrl_e187 on gs14 GPU G (refuses a GPU showing >= 100 MiB); output copied back.
G=$1; S="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14"
$S "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && u=\$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d \" \"); [ \$u -lt 100 ] || exit 3; source code/env187.sh && CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0187/triton_kb python -u code/kbench187.py out/kbench187.json 256 20 > logs/kbench187.log 2>&1'"; rc=$?
ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14 "cd /SSD/actquant_rloop/e185/assets/E-0187 && tar cf - out/kbench187.json logs/kbench187.log 2>/dev/null" | tar xf - -C /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187
exit $rc
