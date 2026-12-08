#!/bin/bash
# launch.sh: the registered full run of E-0051 = 20 configurations (8 Qwen3-8B, 12 Llama-3.1-8B-Instruct), each in both
# modes (fake, packed) inside one run51.py process, full item counts (gov 16, wiki 32, json_kv 200, niah 100: run51.py
# defaults). 3 detached shards, one GPU each, on gs15 GPUs that are free at launch (no process, < 1 GB used; at most 3,
# per the brief). Each shard writes results/full/<run_id>/ and its own jobs.jsonl lines (code/job.sh, rules 4-6).
set -eu
cd /SSD/actquant_rloop/work/rloop/experiments/E-0051
IN=/SSD/actquant_rloop/E-0051/nas/actquant/rloop/experiments/E-0051/results/inputs   # see results/inputs/POINTER.md
for f in llama.pt qwen3.pt cfgs.json; do test -s $IN/$f || { echo "missing $IN/$f"; exit 2; }; done
BUSY=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
FREE=()
while IFS=, read -r idx mem uuid; do
  mem=${mem// MiB/}; mem=${mem// /}; uuid=${uuid// /}
  if [ "$mem" -lt 1024 ] && ! grep -q "$uuid" <<<"$BUSY"; then FREE+=("${idx// /}"); fi
done < <(nvidia-smi --query-gpu=index,memory.used,uuid --format=csv,noheader)
echo "free GPUs: ${FREE[*]:-none}"
[ ${#FREE[@]} -ge 3 ] || { echo "need 3 free GPUs, have ${#FREE[@]}: nothing launched"; exit 3; }
Q=s0le6,knap7,band_5.155_01,band_5.155_02,band_5.155_03,band_5.762_00,band_5.762_01,band_5.762_02
LA=b2_g32_t0,b2_g32_t1,b2_g128_t0,b2_g128_t1,b3_g32_t0,b3_g32_t1
LB=b3_g128_t0,b3_g128_t1,b4_g32_t0,b4_g32_t1,b4_g128_t0,b4_g128_t1
bash code/job.sh E-0051-full-qwen3 ${FREE[0]} results/logs/E-0051-full-qwen3.log \
  python3 -u code/run51.py --model qwen3 --cfgs $Q --inputs $IN --out results/full/E-0051-full-qwen3
bash code/job.sh E-0051-full-llama-a ${FREE[1]} results/logs/E-0051-full-llama-a.log \
  python3 -u code/run51.py --model llama --cfgs $LA --inputs $IN --out results/full/E-0051-full-llama-a
bash code/job.sh E-0051-full-llama-b ${FREE[2]} results/logs/E-0051-full-llama-b.log \
  python3 -u code/run51.py --model llama --cfgs $LB --inputs $IN --out results/full/E-0051-full-llama-b
