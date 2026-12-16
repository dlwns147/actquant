#!/bin/bash
# E-0128 p52 width-3 unit cells (gs15 aqrl_main). usage: p52u.sh <gpu> <listfile> <outdir>. Lines: tag (U_st_*_3 -> p52/urun, U_base -> p9/urun). GPU must be < 100 MiB at start.
# Same harness/data as p47/p51 (128 wt2 windows, stride 128, teacher p47/teacher_wt2.pt) but code52 first on the path (3-bit fq125) and the harness copy code52/strided128_p44.py.
G=$1; LF=$2; OD=$3; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; JL=$X/jobs_gs15.jsonl; mkdir -p logs
export TRITON_CACHE_DIR=/tmp/triton52_$G
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy ($U MiB)"; exit 3; }
source code/env128g.sh; export PYTHONPATH=$X/code52:$PYTHONPATH; export CUDA_VISIBLE_DEVICES=$G
CELLS=$(sed "s#^U_base\$#PLAN=p9/urun=U_base:1000#; s#^U_st_\(.*\)_3\$#PLAN=p52/urun=U_st_\1_3:1000#; s#^U_st_\(.*\)_4\$#PLAN=p9/urun=U_st_\1_4:1000#" $LF | paste -sd,)
B=$(basename $LF .txt); s=$(date +%s); echo "{\"run_id\": \"E-0128-p52-$B\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
python -u code52/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p47/teacher_wt2.pt --model $W16 --strides 128 --keep --out $OD --cells "$CELLS" > logs/E-0128-p52-$B.log 2>&1; rc=$?
echo "{\"run_id\": \"E-0128-p52-$B\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s, \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\"}" >> $JL
exit $rc
