#!/bin/bash
# launch.sh: the registered full run, three detached lanes on the PI-assigned GPUs 0, 4, 5 (each refuses a GPU with > 1 GB used).
#  GPU 0: thinking sampled 16K, w4-awqclip, batches 0-2 of 6 (bs 50)       -> results/raw/think_a
#  GPU 4: thinking sampled 16K, w4-awqclip, batches 3-5 of 6               -> results/raw/think_b
#  GPU 5: non-thinking greedy + sample 1K, w4-awqclip, 300 items (bs 100)  -> results/raw/nothink
#         then the reference rerun: E-0068 a4 weights, first batch only (100 items nothink, 50 items thinking) -> results/raw/ref
# Batches, items, caps and per-item sampler seeds are E-0076's (gsm76.py is its copy plus --bidx to pick batches).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0081 || exit 1
[ -f results/sanity.json ] && [ -f /SSD/huggingface/actquant_E-0081/qweights/w4-awqclip/w4.safetensors ] || { echo "no weights / sanity yet"; exit 2; }
for g in 0 4 5; do
  m=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits) || exit 5
  [ "$m" -lt 1024 ] || { echo "launch refused: GPU $g has $m MiB in use; nothing started" >&2; exit 5; }
done
grep -q 'E-0081-think-a' jobs.jsonl && { echo "already launched" >&2; exit 4; }
mkdir -p results/raw results/logs
R="python code/gsm76.py --arm w4-awqclip"
setsid nohup bash code/step.sh E-0081-think-a 0 "$R --runs think:sample:16384 --bs 50 --bidx 0,1,2 --out results/raw/think_a" > results/logs/lane_think_a.out 2>&1 &
setsid nohup bash code/step.sh E-0081-think-b 4 "$R --runs think:sample:16384 --bs 50 --bidx 3,4,5 --out results/raw/think_b" > results/logs/lane_think_b.out 2>&1 &
setsid nohup bash -c 'bash code/step.sh E-0081-nothink 5 "'"$R"' --runs nothink:greedy:1024,nothink:sample:1024 --bs_nothink 100 --out results/raw/nothink"; bash code/step.sh E-0081-ref 5 "python code/gsm76.py --arm a4 --runs nothink:greedy:1024,nothink:sample:1024,think:sample:16384 --bs 50 --bs_nothink 100 --bidx 0 --out results/raw/ref"' > results/logs/lane_g5.out 2>&1 &
sleep 2; echo launched
