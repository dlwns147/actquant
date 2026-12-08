#!/bin/bash
# E-0044 sanity + one-item smoke (runs inside the actquant image, cwd /NAS/SJ/actquant/search).
# 1 parser / prompt fixtures; 2 FP16 head identification + FP16 sanity (results/heads, production, run once);
# 3 alloc 0 generation until 1 eligible event (<= 15 prompts); 4 panel selection; 5 restore panel; 6 aggregate.
set -e -o pipefail
E=/NAS/SJ/actquant/rloop/experiments/E-0044
R=$E/results
S=$R/smoke
mkdir -p $S/raw/gen $S/raw/panel $R/heads
python3 -u $E/code/test_parser.py 2>&1 | tee $S/test_parser.log
[ -f $R/heads/fp16_sanity_summary.json ] || python3 -u $E/code/heads.py --out $R/heads
rm -f $S/raw/gen/* $S/raw/panel/*
python3 -u $E/code/gen.py --alloc 0 --out $S/raw/gen --items 0-14 --stop_after_eligible 2
python3 -u $E/code/select_panel.py --gen $S/raw/gen --out $S/raw/panel --allocs 0-0 --expect 0
python3 -u $E/code/panel.py --alloc 0 --gen $S/raw/gen --panel $S/raw/panel/panel.json --heads $R/heads/heads.json --out $S/raw/panel
python3 -u $E/code/aggregate.py --gen $S/raw/gen --panel $S/raw/panel --heads $R/heads --out $S --allocs 0-0 --boot 400
