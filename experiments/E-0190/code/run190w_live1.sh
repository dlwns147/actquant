#!/bin/bash
# live check + smoke + profile on the rec_cal_01 records (rec_cal_00 still recording); same calls as run190w.sh live / smoke. cwd E-0190
set -eu; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; R=/SSD/actquant_rloop/E-0190; G=$R/out/rec190w/rec_cal_01.jsonl.gdnw.pt; J="--jobs specs/replay_w.txt --root $R --only rec_cal_01"
mkdir -p results out/w_smoke; python -u $C/replay190w.py live $J --weights $G --out results/live190w_01.json --max 4 > logs/w_live1.log 2>&1 || { tail -20 logs/w_live1.log; exit 1; }
tail -4 logs/w_live1.log
python -u $C/replay190w.py run $J --basis out/basis --weights $G --outdir out/w_smoke --max 1 --layers 12,13 > logs/w_smoke1.log 2>&1 || { tail -20 logs/w_smoke1.log; exit 1; }
python -u $C/replay190w.py run $J --basis out/basis --weights $G --outdir out/w_prof --profile 20 > logs/w_prof1.log 2>&1; tail -2 logs/w_smoke1.log logs/w_prof1.log
