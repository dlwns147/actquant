#!/bin/bash
# short set, rec_cal_00 records, shard $1 (I/N); same call as run190w.sh run. cwd E-0190
set -eu; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; R=/SSD/actquant_rloop/E-0190; mkdir -p out/w; L=logs/w_run_s0_${1%/*}.log
python -u $C/replay190w.py run --jobs specs/replay_w.txt --root $R --only rec_cal_00 --shard $1 --basis out/basis --weights $R/out/rec190w/rec_cal_00.jsonl.gdnw.pt --outdir out/w > $L 2>&1 || { tail -n 20 $L; exit 1; }
tail -n 8 $L
