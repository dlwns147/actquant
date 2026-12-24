#!/bin/bash
# run194hz.sh ARM...: step 64m, specs/hm_ARM.json -> E-0194/b/hm_ARM.jsonl (A2u*: A2 static; HC*: HX1017 + compensation; F1u*: switch F1 -> A2)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194hm_${CUDA_VISIBLE_DEVICES:-0} E194_COPY=0 E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2
for a in "$@"; do S=specs/hm_$a.json; L=logs/hm_$a.log; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
case $a in HX) P=$C/E-0190/code/br190.py; export E168_PLAN=$A/E-0183/plans/HX1017.pt;; A2u*) P=$C/E-0191/code/cmp191.py; export E168_PLAN=$A/E-0194/A2.pt E191_CMP=A2;; HC*) P=$C/E-0191/code/cmp191.py; export E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2;; F1u*) P=$C/E-0194/code/sw194.py; export E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u;; *) exit 3;; esac
python -u $P --spec $S --out $A/E-0194/b/hm_$a.jsonl > $L 2>&1 && { grep "ALL CHECKS\|rows asked" $L | cut -c1-200; echo "$a ok"; } || { rc=1; tail -n 12 $L | cut -c1-400; echo "$a FAIL"; }; done; exit $rc
