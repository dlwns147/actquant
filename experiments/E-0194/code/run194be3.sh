#!/bin/bash
# run194be3.sh (= be2 + DB7u, Fu, FRu, MXu of step 39) ARM CHUNK: = run194be.sh + ARM D9u (step 34, plan D9), benchmark (88 MATH + 546 ZebraLogic), weak writes compensated at unchanged widths (cmp191.py); ARM C9u = plan C9 (built without accuracy), HC = HX1017 -> E-0194/b/ARM_CHUNK.jsonl. Settings of RSR (E190_LAM 32, E190_EPS .2)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191; O=$A/E-0194/b; [ "$E170_DM" = 1 ] || exit 2; S=specs/b$1_$2.json; L=logs/b$1_$2.log
case $1 in DB7u) export E168_PLAN=$A/E-0189/plans/DB7.pt E191_CMP=DB7_u1;; Fu|FRu|MXu) export E168_PLAN=$A/E-0194/${1%u}.pt E191_CMP=$1;; D9u) export E168_PLAN=$A/E-0194/D9.pt E191_CMP=D9u;; C9u) export E168_PLAN=$A/E-0194/C9.pt E191_CMP=C9u;; HC) export E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2;; *) exit 3;; esac
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194be E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0191/code/cmp191.py --spec $S --out $O/$1_$2.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep "cmp191\]" $L | cut -c1-300; echo ok
