#!/bin/bash
# E-0059 pass 2: the restore arms (spike / fisher / rand) on the 100 + 100 development items, one detached job per task
# (GPU 0: MK-NIAH 16K, GPU 2: lookup 8K) via launch_one.sh (jobs.jsonl lines, START / EXIT stamps, end line).
# Usage: bash code/launch.sh <base: 3|2>   (2 only when the pooled base3 gap from pass 1 is < 10 pp; then base2 itself
# is added to the arms, and results/arms_b2.json must exist, built from results/fisher_b2).
set -eu
B=${1:?base bits}
X=/SSD/actquant_rloop/work/rloop/experiments/E-0059
cd $X
test -f results/arms_b$B.json
ARMS=spike,fisher,rand
[ "$B" = 2 ] && ARMS=base2,spike,fisher,rand
bash code/launch_one.sh E-0059-p2-b$B-mkniah16k 0 "python -u code/run59.py --task mkniah16k --arms $ARMS --arms-file results/arms_b$B.json --out results/full --n 100"
bash code/launch_one.sh E-0059-p2-b$B-lookup8k 2 "python -u code/run59.py --task lookup8k --arms $ARMS --arms-file results/arms_b$B.json --out results/full --n 100"
