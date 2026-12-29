#!/bin/bash
# run271b2.sh bench | PART: price271f.py: bench, then text 0 of the need weights against the file of the slow code (time and difference)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2
export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 KVC=KIVI179 KREF=4 S=4224 SEED=0 KVSIGN=1 STATE=1
python -u $C/price271f.py bench 2>&1 | grep -v Warn | tail -25 | cut -c1-600; [ "${1:-}" = bench ] && exit
WEIGHTS=$A/E-0194/wneed271.npz python -u $C/price271f.py out/f/p271f_test.npz r104_0,r104_1 E 0 1 1 2>&1 | grep -v Warn | tail -12 | cut -c1-600
python -I $C/price271f.py cmp out/f/p271_need_0-2.npz out/f/p271f_test.npz
