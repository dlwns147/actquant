#!/bin/bash
# launch.sh: the registered full run, one detached lane per arm on the PI-assigned GPUs 0 and 2 (each refuses a GPU with > 1 GB used).
#  GPU 0: w4-awqonly   nothink greedy + sample 1K (bs 100), thinking sampled 16K (bs 50) over 300 items -> results/raw/w4-awqonly
#  GPU 2: w4-awqclipstd same                                                                           -> results/raw/w4-awqclipstd
# Items, caps, batches and per-item sampler seeds are E-0081's / E-0076's gsm76.py.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0086 || exit 1
for A in w4-awqonly w4-awqclipstd; do [ -f /SSD/huggingface/actquant_E-0086/qweights/$A/w4.safetensors ] || { echo "no weights $A"; exit 2; }; done
[ -f results/sanity.json ] || { echo "no sanity"; exit 2; }
for g in 0 2; do
  m=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits) || exit 5
  [ "$m" -lt 1024 ] || { echo "launch refused: GPU $g has $m MiB in use; nothing started" >&2; exit 5; }
done
grep -q '"E-0086-awqonly"' jobs.jsonl && { echo "already launched" >&2; exit 4; }
mkdir -p results/raw results/logs
R="--runs nothink:greedy:1024,nothink:sample:1024,think:sample:16384 --bs 50 --bs_nothink 100"
setsid nohup bash code/step.sh E-0086-awqonly 0 "python code/gsm76.py --arm w4-awqonly $R --out results/raw/w4-awqonly" > results/logs/lane_awqonly.out 2>&1 &
setsid nohup bash code/step.sh E-0086-awqclipstd 2 "python code/gsm76.py --arm w4-awqclipstd $R --out results/raw/w4-awqclipstd" > results/logs/lane_awqclipstd.out 2>&1 &
sleep 2; echo launched
