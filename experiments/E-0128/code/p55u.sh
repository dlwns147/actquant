#!/bin/bash
# E-0128 p55 head width-3 cells (aqrl_main). usage: p55u.sh <gpu> <listfile> <outdir>. Lines: tag H_st_<j>_<h>_3 (-> p55/urun). Copy of p52u.sh (code52 first on path: 3-bit fq125).
G=$1; LF=$2; OD=$3; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; JL=$X/jobs_gs15.jsonl; mkdir -p logs
export TRITON_CACHE_DIR=/tmp/triton55_$G
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy ($U MiB)"; exit 3; }
source code/env128g.sh; export PYTHONPATH=$X/code52:$PYTHONPATH; export CUDA_VISIBLE_DEVICES=$G
CELLS=$(sed "s#^H_st_\(.*\)_3\$#PLAN=p55/urun=H_st_\1_3:1000#" $LF | paste -sd,)
B=$(basename $LF .txt); s=$(date +%s); echo "{\"run_id\": \"E-0128-p55-$B\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G, \"eta_s\": 700}" >> $JL
python -u code52/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p47/teacher_wt2.pt --model $W16 --strides 128 --keep --out $OD --cells "$CELLS" > logs/E-0128-p55-$B.log 2>&1; rc=$?
echo "{\"run_id\": \"E-0128-p55-$B\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s, \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\"}" >> $JL
exit $rc
