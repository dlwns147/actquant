#!/bin/bash
# E-0055 full scoring: exactly the registered 3 arms (FP16, knapsack finals:13, s0le:6 at 5.762) x 727 unique questions
# (4 HELMET ICL tasks), real + content-free prompts, full label sets, greedy production generation. Detached jobs with
# jobs.jsonl lines (code/job.sh). Assigned GPUs (brief): 7, and 4 only if it is free at launch.
#   2-GPU plan (GPU 4 free): GPU 7: fp16 + knapsack-a (trec_coarse, trec_fine, banking77); GPU 4: s0le + knapsack-b (clinic150)
#   1-GPU plan: GPU 7: fp16 + knapsack concurrently; s0le starts when the fp16 job's process ends.
# Usage: bash code/launch.sh            (run from anywhere)
E=/SSD/actquant_rloop/work/rloop/experiments/E-0055; R=$E/results/raw/shards; mkdir -p $R
free() { local u; u=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$1 '$1==g{print $2}');
         [ -n "$u" ] && [ "$u" -lt 1024 ] && [ -z "$(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader)" ]; }
free 7 || { echo "GPU 7 is not free; not launching"; exit 1; }
T3="icl_trec_coarse icl_trec_fine icl_banking77"
if free 4; then
  bash $E/code/job.sh 7 E-0055-full-fp16 fp16 $R/fp16.jsonl
  bash $E/code/job.sh 7 E-0055-full-knapsack-a knapsack $R/knapsack_a.jsonl --tasks $T3
  bash $E/code/job.sh 4 E-0055-full-s0le s0le $R/s0le.jsonl
  bash $E/code/job.sh 4 E-0055-full-knapsack-b knapsack $R/knapsack_b.jsonl --tasks icl_clinic150
else
  bash $E/code/job.sh 7 E-0055-full-fp16 fp16 $R/fp16.jsonl
  bash $E/code/job.sh 7 E-0055-full-knapsack knapsack $R/knapsack.jsonl
  P=$(grep '"E-0055-full-fp16", "event": "submitted"' $E/jobs.jsonl | tail -1 | python3 -c "import json,sys; print(json.loads(sys.stdin.read())['pid'])")
  # s0le waits for the fp16 job (same GPU 7, memory); job.sh puts the wait inside the logged command
  WAIT_PID=$P bash $E/code/job.sh 7 E-0055-full-s0le s0le $R/s0le.jsonl
fi
