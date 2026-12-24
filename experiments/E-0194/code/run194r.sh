#!/bin/bash
# run194r.sh SPEC: step 36, HX1017 7 MB + compensated writes + loss of old content only while thinking (rcmp194.py). bHPT_00 ... -> E-0194/b/HPT_00.jsonl; fHPT_0a ... -> E-0191/out/f/fHPT_0a.jsonl; p36_smoke -> E-0194/b/p36_smoke.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; S=specs/$1.json; L=logs/r_$1.log; case $1 in b*) O=$A/E-0194/b/${1#b}.jsonl;; f*) O=out/f/$1.jsonl;; *) O=$A/E-0194/b/$1.jsonl;; esac
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194r E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2 E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/rcmp194.py --spec $S --out $O > $L 2>&1 || { tail -n 20 $L | cut -c1-600; exit 1; }; grep "cmp191\]\|rcmp194\]" $L | cut -c1-300; echo ok
