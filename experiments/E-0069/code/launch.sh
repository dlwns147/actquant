#!/bin/bash
# E-0069 full run: the 64 unit documents (32 pg19 + 32 freelaw), all streams, one detached job on GPU 3
# (two batches of 32; no-op splices on the first batch).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0069
bash code/job.sh E-0069-full 3 python -u code/run69.py --docs results/docs.pt --split unit --batch 32 --noop first --out results/raw
