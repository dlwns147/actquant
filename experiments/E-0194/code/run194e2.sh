#!/bin/bash
# run194e.sh ARM...: step 35, texts that ended inside the thinking go on after </think>, each in its own arm's state -> E-0194/b/e35_ARM.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; HX=$A/E-0183/plans/HX1017.pt
export E190_LAM=32 E190_EPS=0.2 E191_RSR=0 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194e; rc=0
for a in "$@"; do S=specs/e35_$a.json; L=logs/e35_$a.log; export E168_PLAN=$HX E191_LIN=S77 E191_CMP=HX1017_u2 E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
  case $a in RSR) P=$C/E-0190/code/br190.py;; DBR) P=$C/E-0190/code/br190.py; export E168_PLAN=$A/E-0189/plans/DB7.pt;; D22) P=$C/E-0194/code/res194.py; export E168_PLAN=$A/E-0189/plans/DB7.pt;; HC) P=$C/E-0191/code/cmp191.py;; C9u|D9u) P=$C/E-0191/code/cmp191.py; export E168_PLAN=$A/E-0194/${a%u}.pt E191_CMP=$a;; PT) P=$C/E-0194/code/lin194g.py;; ET) P=$C/E-0194/code/lin194g.py; export E191_LIN=E77;; HPT|HET) P=$C/E-0194/code/rcmp194.py;; *) exit 3;; esac
  python -u $P --spec $S --out $A/E-0194/b/e35_$a.jsonl --stat-from 100000 > $L 2>&1 && echo "$a ok" || { rc=1; echo "$a FAILED"; tail -n 12 $L | cut -c1-400; }; done; exit $rc
