#!/bin/bash
# run194k2.sh SPEC: step 37, exact state, all decays doubled (lin194k.py). p37_* -> E-0194/b/SPEC.jsonl, fK2_* -> E-0191/out/f/SPEC.jsonl; a 300-token smoke first
set -u; export E191_RSR=0 E194_K=2; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; case $1 in f*) O=out/f;; *) O=$A/E-0194/b;; esac
export E190_LAM=32 E190_EPS=0.2 TRITON_CACHE_DIR=/tmp/triton_194k2 PYTHONPATH=$C/E-0190/code:$C/E-0191/code:${PYTHONPATH:-} E168_PLAN=$A/E-0183/plans/HX1017.pt
E93_MF=6 python -u $C/E-0194/code/lin194k.py --spec specs/p37_smoke.json --out /tmp/k2s_$1.jsonl > logs/k2_$1_s.log 2>&1 || { tail -n 15 logs/k2_$1_s.log | cut -c1-500; exit 1; }; grep "lin194k\]" logs/k2_$1_s.log
E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/$1.json'))['rows']))") python -u $C/E-0194/code/lin194k.py --spec specs/$1.json --out $O/$1.jsonl > logs/k2_$1.log 2>&1 || { tail -n 15 logs/k2_$1.log | cut -c1-500; exit 1; }; grep "lin194k\]\|done {" logs/k2_$1.log | cut -c1-250; echo ok
