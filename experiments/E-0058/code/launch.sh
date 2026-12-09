#!/bin/bash
# E-0058 full run: exactly the registered cells — 6 arms (fp, b0, prodW, attnQK, k8, prodW_aff) x 200 prompts of the
# locked manifest per length — as ONE detached job on GPU 3 (prereg "Where"): 32K first, then 8K.
# Writes results/raw/rows_L<len>.jsonl (resumable: a restart skips finished (prompt, arm) pairs).
set -u
ROOT=/SSD/actquant_rloop/work/rloop
cd $ROOT || exit 1
u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 3)
[ "$u" -lt 1024 ] || { echo "GPU 3 busy ($u MiB): not launching"; exit 1; }
O=experiments/E-0058/results/raw
mkdir -p $O
bash experiments/E-0058/code/launch_one.sh E-0058-full 3 "PYTHONDONTWRITEBYTECODE=1 python -u experiments/E-0058/code/run58.py --length 32768 --n 200 --out $O && PYTHONDONTWRITEBYTECODE=1 python -u experiments/E-0058/code/run58.py --length 8192 --n 200 --out $O"
