#!/bin/bash
# short set, rec_cal_01 records only (same call as run190w.sh run; out/w, existing files are skipped there). cwd E-0190
set -eu; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; R=/SSD/actquant_rloop/E-0190; mkdir -p out/w
python -u $C/replay190w.py run --jobs specs/replay_w.txt --root $R --only rec_cal_01 --basis out/basis --weights $R/out/rec190w/rec_cal_01.jsonl.gdnw.pt --outdir out/w > logs/w_run_s1.log 2>&1 || { tail -n 20 logs/w_run_s1.log; exit 1; }
tail -n 8 logs/w_run_s1.log
