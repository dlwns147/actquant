#!/bin/bash
# E-0057 full run: exactly the registered cells — 6 arms (fp, s4_ing, s3_ing, s2_ing, s3_dec, kv2) x 200 prompts of
# the locked manifest per length — as two detached jobs: 8K on GPU 1, 32K on GPU 6 (prereg "Where").
# Each job writes results/raw/rows_L<len>.jsonl (resumable: a restart skips finished (prompt, arm) pairs).
set -u
ROOT=/SSD/actquant_rloop/work/rloop
cd $ROOT || exit 1
for g in 1 6; do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)
  [ "$u" -lt 1024 ] || { echo "GPU $g busy ($u MiB): not launching"; exit 1; }
done
O=experiments/E-0057/results/raw
mkdir -p $O
bash experiments/E-0057/code/launch_one.sh E-0057-full-8k 1 "python -u experiments/E-0057/code/run57.py --length 8192 --n 200 --out $O"
bash experiments/E-0057/code/launch_one.sh E-0057-full-32k 6 "python -u experiments/E-0057/code/run57.py --length 32768 --n 200 --out $O"
