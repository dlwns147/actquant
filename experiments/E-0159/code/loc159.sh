#!/bin/bash
# loc159.sh plan layers-csv tag : parity (dep) of one plan on a layer subset, to localise an outlier
python code/parity159.py cap/cap_a.pt plans/plan_$1.pt results/par_$1_L$3.json dep 2048 $2 64
