#!/bin/bash
# E-0128 p51 head-unit cells (gs15 aqrl_main). usage: p51u.sh <gpu> <listfile> <outdir>. Lines of listfile: tag (H_st_* -> p51/urun, U_base -> p9/urun). GPU must be < 100 MiB at start.
# Same harness/data as p47 (128 wt2 windows, stride 128, teacher p47/teacher_wt2.pt). Cells -> <outdir>/PLAN_<tag>_m1000_s128.json (per_item_whole = 128 per-window JSD).
G=$1; LF=$2; OD=$3; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; JL=$X/jobs_gs15.jsonl; mkdir -p logs
export TRITON_CACHE_DIR=/tmp/triton51_$G
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy ($U MiB)"; exit 3; }
source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G
CELLS=$(sed 's#^U_base$#PLAN=p9/urun=U_base:1000#; s#^H_st_.*#PLAN=p51/urun=&:1000#' $LF | paste -sd,)
B=$(basename $LF .txt); s=$(date +%s); echo "{\"run_id\": \"E-0128-p51-$B\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
python -u code/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p47/teacher_wt2.pt --model $W16 --strides 128 --keep --out $OD --cells "$CELLS" > logs/E-0128-p51-$B.log 2>&1; rc=$?
echo "{\"run_id\": \"E-0128-p51-$B\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s, \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\"}" >> $JL
exit $rc
