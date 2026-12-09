#!/bin/bash
# E-0070 full run: the frozen panel (results/panel_ids.pt, 145 PG-19 + 200 FreeLaw, refrozen in exec_2) on Qwen3.5-4B
# (decides) and Qwen3.5-2B (secondary), every registered stream: fp, pert (l0q4 + release at T_r), kvswap, recip, and
# the secondary wpert family (layer-0 GDN linears at AWQ+GPTQ W3 during [0, T_r)) with its kvswap / recip; D = 5376
# for both models (results/clock.json). Per model: 'main' = fp/pert/kvswap/recip + no-op splices on the first batch,
# 'w' = fp/wpert/wkvswap/wrecip (fp re-run in 'w', checked identical by aggregate.py / finalize.sh).
#
# Schedule (launch_1 issue 1; measured by E-0070-memprobe, results/memprobe/{4b,2b}.json, GPU 3 alone):
#   two detached chains on GPU 3, each running its two jobs SEQUENTIALLY (code/job.sh with WAIT=1: the chain waits on
#   its own child, never polls a pid):
#     chain-4b: E-0070-full-4b-main then E-0070-full-4b-w, batch 32 (process peak 46,330 MiB incl. CUDA context)
#     chain-2b: E-0070-full-2b-main then E-0070-full-2b-w, batch 48 (process peak 31,360 MiB)
#   At most one 4B and one 2B process at once: worst-case sum of peaks 77,690 MiB of 97,887 MiB (95.6 GiB); margin
#   20,197 MiB (19.7 GiB). Both peaks are the 4096-token prefill (the decode-time cache set is below it).
# Each job writes its launch line when it starts, its submitted line (pid, host) and its own end line (code/job.sh).
# Resume after an interruption needs the same batch size (B4 / B2 below) and the same output folder.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0070
source code/env.sh
B4=32; B2=48
GPU=3
mkdir -p $RAW70/full results/logs
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU)
[ "$used" -lt 1024 ] || { echo "GPU $GPU has $used MiB in use: not launching"; exit 1; }
C4="WAIT=1 bash code/job.sh E-0070-full-4b-main $GPU python -u code/run70.py --model 4b --docs results/panel_ids.pt --D 5376 --batch $B4 --arms main --noop first --out $RAW70/full/4b-main; \
WAIT=1 bash code/job.sh E-0070-full-4b-w $GPU python -u code/run70.py --model 4b --docs results/panel_ids.pt --D 5376 --batch $B4 --arms w --wq results/qweights/4b/w3_L1.safetensors --noop none --out $RAW70/full/4b-w"
C2="WAIT=1 bash code/job.sh E-0070-full-2b-main $GPU python -u code/run70.py --model 2b --docs results/panel_ids.pt --D 5376 --batch $B2 --arms main --noop first --out $RAW70/full/2b-main; \
WAIT=1 bash code/job.sh E-0070-full-2b-w $GPU python -u code/run70.py --model 2b --docs results/panel_ids.pt --D 5376 --batch $B2 --arms w --wq results/qweights/2b/w3_L1.safetensors --noop none --out $RAW70/full/2b-w"
nohup bash -c "$C4" > results/logs/E-0070-chain-4b.log 2>&1 &
echo "chain-4b driver pid $! (log results/logs/E-0070-chain-4b.log)"
nohup bash -c "$C2" > results/logs/E-0070-chain-2b.log 2>&1 &
echo "chain-2b driver pid $! (log results/logs/E-0070-chain-2b.log)"
