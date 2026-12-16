#!/bin/bash
# E-0128 p43 GPU prep chain (gs15 aqrl_main). usage: p43run.sh <gpu>. Order: mh corpus (CPU) -> wikigen (GPU) -> calib mh, wg -> CE. Starts only if GPU < 100 MiB. Writes p43/prep.done.
G=$1; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; mkdir -p p43 logs
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy"; exit 3; }
export CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=/tmp/triton43_$G; JL=$X/jobs_gs15.jsonl; s=$(date +%s)
echo "{\"run_id\": \"E-0128-p43prep\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
( source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh
  [ -e p43/calib_mh_ids.pt ] || python code/p43_corpus_h.py > logs/E-0128-p43-corpus_h.log 2>&1 || exit 1
  ( source code/env128g.sh; [ -e p43/calib_wg_ids.pt ] || python -u code/p43_wikigen.py > logs/E-0128-p43-wikigen.log 2>&1 ) || exit 1
  for c in mh wg; do [ -e p43/calib_$c.pt ] || python -u code/calib119.py --model $W16 --corpus p43/calib_${c}_ids.pt --out p43/calib_$c.pt > logs/E-0128-p43-calib_$c.log 2>&1 || exit 1; done
  python -u code/p43_ce.py > logs/E-0128-p43-ce.log 2>&1 || exit 1; touch p43/prep.done ); rc=$?
echo "{\"run_id\": \"E-0128-p43prep\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
