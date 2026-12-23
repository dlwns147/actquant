#!/bin/bash
# run194u.sh NAME ARGS of dump194.py after the prefix -> E-0194/dump/NAME_*.npz, log E-0191/logs/dump_NAME.log
set -u; A=/SSD/actquant_rloop; mkdir -p $A/E-0194/dump; L=$A/E-0191/logs/dump_$1.log; N=$1; shift; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u $A/work/rloop/experiments/E-0194/code/dump194.py $A/E-0194/dump/$N "$@" > $L 2>&1; r=$?; grep -v Warning $L | tail -n 6 | cut -c1-300; exit $r
