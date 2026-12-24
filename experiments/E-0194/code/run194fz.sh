#!/bin/bash
# run194fz.sh ARM K: step 62, 546 never-used puzzles (bfz_ARM_K.json): HX = HX1017 as deployed (br190), HC = HX1017 + write compensation (cmp191) -> E-0194/b/bfz_ARM_K.jsonl. Settings of run194be6.sh
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; mkdir -p $A/E-0194/b $A/E-0191/logs; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; S=specs/bfz_$1_$2.json; L=logs/bfz_$1_$2.log
export E168_PLAN=$A/E-0183/plans/HX1017.pt E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194fz_${CUDA_VISIBLE_DEVICES:-0} E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
case $1 in HX) P=$C/E-0190/code/br190.py;; HC) P=$C/E-0191/code/cmp191.py; export E191_CMP=HX1017_u2;; *) exit 3;; esac
python -u $P --spec $S --out $A/E-0194/b/bfz_$1_$2.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; tail -n 2 $L | cut -c1-300; echo ok
