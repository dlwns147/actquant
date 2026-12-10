#!/bin/bash
# E-0096 finalize: all four arms must have 200 rows (exit 4 otherwise); then python scripts/score.py experiments/E-0096 --out experiments/E-0096/verdict.json (project root).
source /SSD/actquant_rloop/work/rloop/experiments/E-0096/code/env.sh; cd $TF5
python $E96/code/finalize96.py /SSD/actquant_rloop/E-0096/raw $E96/results
