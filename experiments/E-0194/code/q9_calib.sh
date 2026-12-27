#!/bin/bash
# q9_calib.sh (run through q9_sjob.sh): column weights, damage price and uniform plans of the 9B
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; Q=$A/E-0194/q9; mkdir -p $Q/logs
source $C/E-0067/code/env.sh
python -u $C/E-0194/code/q9_calib.py > $Q/logs/calib.log 2>&1 || { tail -n 25 $Q/logs/calib.log | cut -c1-500; exit 1; }; grep "q9calib\|wall_s" $Q/logs/calib.log | cut -c1-600
