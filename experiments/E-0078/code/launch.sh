#!/bin/bash
# 3 arms x 120 problems (2 batches of 60 each, sequential in the job). Each job tries finalize at its end (completes after the last arm).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0078
for x in kv4:1 kv2:2 prog:6; do arm=${x%%:*}
bash code/job.sh E-0078-full-$arm ${x##*:} "python code/run78.py --arm $arm --out results/raw; rc=\$?; flock results/.finlock bash code/finalize.sh; (exit \$rc)"; done
