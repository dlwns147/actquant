#!/bin/bash
# E-0060 full run: the 5 registered configurations (knap7, band_5.762_00/01/02 on 4 tasks x 100 items; fp16 on 2 ICL tasks x 50 items),
# one detached job each on GPUs 0 and 1 (prereg Where), rules 4-6 via code/job.sh. Refuses if a target GPU has > 1 GB used before launch.
set -eu
E=/SSD/actquant_rloop/work/rloop/experiments/E-0060
for g in 0 1; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g); [ "$u" -lt 1024 ] || { echo "GPU $g busy ($u MiB)"; exit 2; }; done
L() { bash $E/code/job.sh E-0060-full-$1 $2 bash $E/code/run_cfg.sh $1 $E/results/raw/$1 $3; }
L knap7 0 100; L band_5.762_00 0 100; L fp16 0 50
L band_5.762_01 1 100; L band_5.762_02 1 100
