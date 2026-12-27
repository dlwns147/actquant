#!/bin/bash
# run179s.sh [s179j] [s179p] [s179s] [s179u] (through gs14b.sh GPU run179s.sh s179j s179p s179s s179u): GPU smoke of step 179 (window of win179.py), one GPU, about 24 GiB, inside the container (gs14b.sh). s179j = our tables (joint179), s179p = PM-KVQ on the 8-bit state (joint179p), s179s = GGA + PW with fixed 2-bit KV (joint179s), s179u = 2611.38968's cell, uniform 8-bit state + 2-bit KV (joint179u); none = all four
#  Per arm: mk179.py smoke's spec (16 texts in 8 slots, 600 to 1,000 new tokens, small caps), all checks of the driver on, every token of slots 0 to 2, layers 0 and 7 against ref179.py; then bytes and widths against mk179.py's formula. Arm j runs twice: every row must be the same. Then once more with KVSIGN=1: rows with a prompt under 128 tokens read exact KV up to 128 tokens, so their first tokens must be those of KVSIGN 0 (mk179.py sign).
#  q179bN0 q179bN1 q179bG0 q179bG1: the KVSIGN check pair (mk179.py static8; 200 rows, 50 slots, KVSIGN from the spec's head, light checks); ends with 'SPEC complete'. One spec a GPU
#  Prints '[w179] memory:' = torch's peak beside the ledger. Ends with 's179X SMOKE PASS' per arm. Outputs E-0194/b/s179*.jsonl*, logs E-0191/logs/s179*.log
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || { echo "E170_DM is not 1: start it through gs14b.sh"; exit 2; }; O=$A/E-0194/b; mkdir -p $O logs; nvidia-smi -L; bad=0; [ $# = 0 ] && set -- s179j s179p s179s s179u; unset KVSIGN
export E190_LAM=32 E190_EPS=0.2 E194_COPY=0 J115_CHK=1 W179_ROWS=3 W179_LAYERS=0,7 E93_MF=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}; unset J157_CRC RF_MF RF_SAVE RF_STOP RF_STORE PKV163 PKV164
case "$*" in *s179*) python3 $C/mk179.py smoke || exit 2;; esac; case "$*" in *q179b*) python3 $C/mk179.py static8 || exit 2;; esac
run() { # ARM NAME
 local a=$1 n=$2 d; unset E194_PLANB E194_CMPB
 case $a in j) d=joint179; export E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8a E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2;; p) d=joint179p; export E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h;; s) d=joint179s; export E168_PLAN=$A/E-0189/plans/DB7.pt E191_CMP=DB7_u2;; u) d=joint179u; export E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2;; *) return 3;; esac
 export TRITON_CACHE_DIR=/tmp/triton_179_${a}_${CUDA_VISIBLE_DEVICES:-0}
 if python -u $C/refill179.py --driver $d --spec specs/s179$a.json --out $O/$n.jsonl --stat-from 100000 > logs/$n.log 2>&1; then grep "^\[w179\]\|^\[p163\]\|^\[j166u\]\|^\[j107\] check w179\|^\[j107\] check attention\|CHECKS PASS\|^\[refill\] [0-9]" logs/$n.log | cut -c1-600
 else tail -n 25 logs/$n.log | cut -c1-600; echo "$n: the run FAILED"; return 1; fi
 python3 $C/mk179.py check s179$a $O/$n.jsonl; }
pair() { # SPEC
 local n=$1; export E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h E93_MF=50 TRITON_CACHE_DIR=/tmp/triton_179_p_${CUDA_VISIBLE_DEVICES:-0}; unset E194_PLANB E194_CMPB J115_CHK KVSIGN
 python -u $C/refill179.py --driver joint179p --spec specs/$n.json --out $O/$n.jsonl --stat-from 100000 > logs/$n.log 2>&1 || { tail -n 25 logs/$n.log | cut -c1-600; return 1; }
 grep "^\[w179\]\|CHECKS PASS\|^\[refill\] [0-9]" logs/$n.log | cut -c1-600; python3 $C/mk179.py check $n; }
for a in "$@"; do case $a in q179c[NG][0-3]) if pair $a; then echo "$a complete"; else echo "$a FAIL"; bad=1; fi; continue;; esac; a=${a#s179}; r=0; export J115_CHK=1 E93_MF=8; run $a s179$a || r=1; [ $a = j ] && [ $r = 0 ] && { run j s179j_2 && python3 $C/mk179.py same $O/s179j.jsonl $O/s179j_2.jsonl && export KVSIGN=1 && run j s179j_sign && python3 $C/mk179.py sign $O/s179j.jsonl $O/s179j_sign.jsonl || r=1; unset KVSIGN; }; [ $r = 0 ] && echo "s179$a SMOKE PASS" || { echo "s179$a SMOKE FAIL"; bad=1; }; done
exit $bad
