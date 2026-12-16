#!/bin/bash
# E-0128 p47 stride-1 whole-plan cells in H halves of the 128 windows (the 128-request stride-1 run hit a device-side index assert in the fq125 decode path; p29 used 40 requests). usage: p47s1.sh <gpu> <nhalves>; then AQJ72s accuracy on the same GPU.
G=$1; NH=$2; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; export TRITON_CACHE_DIR=/tmp/triton47s_$G; JL=$X/jobs_gs15.jsonl
source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G
CELLS=$(python3 -c "import json;print('PLAN=p9/urun=U_base:1000,'+','.join(f'PLAN=p47/addr={t}:1000' for t in json.load(open('p47/addr/runs.json'))))")
echo "{\"run_id\": \"E-0128-p47-s1halves\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $(date +%s), \"gpu\": $G}" >> $JL
for h in $(seq 0 $((NH - 1))); do
  python3 -c "import json;json.dump(list(range($h,128,$NH)), open('p47/sub_h$h.json','w'))"
  python -u code/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p47/teacher_wt2_s1.pt --model $W16 --strides 1 --sub p47/sub_h$h.json --keep --out p47/cells_whole_s1_h$h --cells "$CELLS" > logs/E-0128-p47-whole1_h$h.log 2>&1 || { echo half $h failed; break; }
done
echo "{\"run_id\": \"E-0128-p47-s1halves\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G}" >> $JL
echo "{\"run_id\": \"E-0128-P47AQJ72s\", \"exp\": \"E-0128\", \"event\": \"launch\", \"status\": \"running\", \"t\": $(date +%s), \"where\": \"gs15 GPU $G (code/p39run.sh via p47s1.sh)\", \"eta\": \"2026-12-16T11:30\", \"note\": \"P47AQJ72s seeds 6-9, 480 rows\"}" >> $JL
bash code/p39run.sh $G P47AQJ72s; true
echo "{\"run_id\": \"E-0128-P47AQJ72s\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"where\": \"gs15 GPU $G\"}" >> $JL
