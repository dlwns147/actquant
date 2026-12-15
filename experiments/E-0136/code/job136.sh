#!/bin/bash
# E-0136 single job (gs15, inside aqrl_main): job136.sh <run_id> <gpu> <command string>. Waits for the GPU to be free (<1.5 GiB), claim dir, started/end lines -> jobs136_gs15.jsonl. cwd /SSD/actquant_rloop/E-0136.
RID=$1; G=$2; shift 2; source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0136 || exit 1; mkdir -p logs cells claims
J=/SSD/actquant_rloop/E-0136/jobs136_gs15.jsonl
while true; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 1500 ] && sleep 15 && u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ') && [ "$u" -lt 1500 ] && break; sleep 45; [ -e STOP ] && exit 0; done
mkdir claims/$RID 2>/dev/null || exit 0
s=$(date +%s); echo "{\"run_id\": \"$RID\", \"exp\": \"E-0136\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $J
export TRITON_CACHE_DIR=/tmp/triton136_$G CUDA_VISIBLE_DEVICES=$G
bash -c "$*" > logs/$RID.log 2>&1; rc=$?
echo "{\"run_id\": \"$RID\", \"exp\": \"E-0136\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $J
rm -rf /tmp/triton136_$G
