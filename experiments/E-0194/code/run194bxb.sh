#!/bin/bash
# run194bx.sh ARM CHUNK: benchmark (88 MATH + 546 ZebraLogic). DBX = DB7 widths, second-pass compensation DB7_u2, plus the forgetting of HX1017's 22 heads (rcmp194b.py, always on); HC2 = HC with fresh seeds; RSR2 = HX1017 uncured with fresh seeds. Settings of RSR
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191; O=$A/E-0194/b; [ "$E170_DM" = 1 ] || exit 2; S=specs/b$1_$2.json; L=logs/b$1_$2.log
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194bx E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))") E168_PLAN=$A/E-0183/plans/HX1017.pt
case $1 in DBX|DBX2) P=$C/E-0194/code/rcmp194b.py; export E168_PLAN=$A/E-0189/plans/DB7.pt E191_CMP=DB7_u2;; HC2) P=$C/E-0191/code/cmp191.py; export E191_CMP=HX1017_u2;; RSR2) P=$C/E-0190/code/br190.py;; *) exit 3;; esac
python -u $P --spec $S --out $O/$1_$2.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep "cmp19[14]\]\|br190\] done" $L | cut -c1-300; echo ok
