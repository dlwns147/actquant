#!/bin/bash
# E-0128 p24b step 3: wait for the W16 unit sweep (12 shards end), then whole-plan cells K3D82,K3D93,JOINT82,JOINT93 (W16 student, bf16 teacher) on GPUs 0,1,2,4
X=/SSD/actquant_rloop/E-0128; cd $X; source code/env128g.sh
until [ $(grep -c 'p24w16u-s[0-9]*.*"event": "end"' jobs_gs15.jsonl) -ge 12 ] || ! pgrep -f p24units_w16 >/dev/null; do sleep 60; done
[ $(ls p24/cells_w16/*.npz | wc -l) -ge 529 ] || { echo "sweep incomplete" > logs/p24addr_w16.status; exit 1; }
i=0; for T in K3D82 K3D93 JOINT82 JOINT93; do G=$(echo 0 1 2 4 | cut -d' ' -f$((i+1))); i=$((i+1))
 ( [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G) -lt 100 ] || exit 9
   export CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=/tmp/triton24a_$G
   echo "{\"run_id\": \"E-0128-p24w16a-$T\", \"event\": \"started\", \"t\": $(date +%s), \"gpu\": $G}" >> jobs_gs15.jsonl
   python -u code/strided128_p8.py --traces p6/traces118p6.json --teacher-file p24/teacher_bf16_120.pt --model /SSD/actquant_rloop/models/Qwen/Qwen3.5-4B --strides 128 --keep --out p24/addr_w16 --cells "PLAN=p24/addr=$T:1000" > logs/E-0128-p24w16a-$T.log 2>&1; rc=$?
   echo "{\"run_id\": \"E-0128-p24w16a-$T\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"gpu\": $G}" >> jobs_gs15.jsonl ) &
done; wait; echo done > logs/p24addr_w16.status
