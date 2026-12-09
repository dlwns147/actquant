#!/bin/bash
# E-0070 full run: the frozen panel (results/panel_ids.pt, 145 PG-19 + 200 FreeLaw) on Qwen3.5-4B (decides) and
# Qwen3.5-2B (secondary), every registered stream: fp, pert (l0q4 + release at T_r), kvswap, recip, and the secondary
# wpert family (layer-0 GDN linears at AWQ+GPTQ W3 during [0, T_r)) with its kvswap / recip; D = 5376 for both models
# (results/clock.json). Four detached jobs on GPU 3 (per model: 'main' = fp/pert/kvswap/recip + no-op splices on the
# first batch, 'w' = fp/wpert/wkvswap/wrecip; the fp stream is re-run in 'w' and checked identical by aggregate.py).
# Each job writes its launch line before starting, its submitted line (pid, host), and its own end line (code/job.sh).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0070
source code/env.sh
B4=${B4:-16}; B2=${B2:-32}
mkdir -p $RAW70/full
bash code/job.sh E-0070-full-4b-main 3 python -u code/run70.py --model 4b --docs results/panel_ids.pt --D 5376 --batch $B4 --arms main --noop first --out $RAW70/full/4b-main
bash code/job.sh E-0070-full-4b-w 3 python -u code/run70.py --model 4b --docs results/panel_ids.pt --D 5376 --batch $B4 --arms w --wq results/qweights/4b/w3_L1.safetensors --noop none --out $RAW70/full/4b-w
bash code/job.sh E-0070-full-2b-main 3 python -u code/run70.py --model 2b --docs results/panel_ids.pt --D 5376 --batch $B2 --arms main --noop first --out $RAW70/full/2b-main
bash code/job.sh E-0070-full-2b-w 3 python -u code/run70.py --model 2b --docs results/panel_ids.pt --D 5376 --batch $B2 --arms w --wq results/qweights/2b/w3_L1.safetensors --noop none --out $RAW70/full/2b-w
