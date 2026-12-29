#!/bin/bash
A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2
export PYTHONPATH=$C:${PYTHONPATH:-} PYTHONDONTWRITEBYTECODE=1 KVC=KIVI179 KREF=4 S=4224 SEED=0 KVSIGN=1 STATE=1
python -u $C/chk271f.py 2>&1 | grep -v Warn | tail -12 | cut -c1-700
