#!/bin/bash
# run179s.sh [s179j] [s179p] [s179s] (through gs14b.sh GPU run179s.sh s179j s179p s179s): GPU smoke of step 179 (window of win179.py), one GPU, about 24 GiB, inside the container (gs14b.sh). s179j = our tables (joint179), s179p = PM-KVQ on the 8-bit state (joint179p), s179s = GGA + PW with fixed 2-bit KV (joint179s); none = all three
#  Per arm: mk179.py smoke's spec (16 texts in 8 slots, 600 to 1,000 new tokens, small caps), all checks of the driver on, every token of slots 0 to 2, layers 0 and 7 against ref179.py; then bytes and widths against mk179.py's formula. Arm j runs twice: every row must be the same.
#  Prints '[w179] memory:' = torch's peak beside the ledger. Ends with 's179X SMOKE PASS' per arm. Outputs E-0194/b/s179*.jsonl*, logs E-0191/logs/s179*.log
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || { echo "E170_DM is not 1: start it through gs14b.sh"; exit 2; }; O=$A/E-0194/b; mkdir -p $O logs; nvidia-smi -L; bad=0; [ $# = 0 ] && set -- s179j s179p s179s
export E190_LAM=32 E190_EPS=0.2 E194_COPY=0 J115_CHK=1 W179_ROWS=3 W179_LAYERS=0,7 E93_MF=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}; unset J157_CRC RF_MF RF_SAVE RF_STOP RF_STORE PKV163 PKV164
python3 $C/mk179.py smoke || exit 2
run() { # ARM NAME
 local a=$1 n=$2 d; unset E194_PLANB E194_CMPB
 case $a in j) d=joint179; export E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8a E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2;; p) d=joint179p; export E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h;; s) d=joint179s; export E168_PLAN=$A/E-0189/plans/DB7.pt E191_CMP=DB7_u2;; *) return 3;; esac
 export TRITON_CACHE_DIR=/tmp/triton_179_${a}_${CUDA_VISIBLE_DEVICES:-0}
 if python -u $C/refill179.py --driver $d --spec specs/s179$a.json --out $O/$n.jsonl --stat-from 100000 > logs/$n.log 2>&1; then grep "^\[w179\]\|^\[p163\]\|^\[j107\] check w179\|^\[j107\] check attention\|CHECKS PASS\|^\[refill\] [0-9]" logs/$n.log | cut -c1-600
 else tail -n 25 logs/$n.log | cut -c1-600; echo "$n: the run FAILED"; return 1; fi
 python3 $C/mk179.py check s179$a $O/$n.jsonl; }
for a in "$@"; do a=${a#s179}; r=0; run $a s179$a || r=1; [ $a = j ] && [ $r = 0 ] && { run j s179j_2 && python3 $C/mk179.py same $O/s179j.jsonl $O/s179j_2.jsonl || r=1; }; [ $r = 0 ] && echo "s179$a SMOKE PASS" || { echo "s179$a SMOKE FAIL"; bad=1; }; done
exit $bad
