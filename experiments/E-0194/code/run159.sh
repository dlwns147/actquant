#!/bin/bash
# run159.sh s159 | bd59b{G,L,T}_NN | bd59b{G,L}_NN{a,b} (halves, 25 rows) | e35_d59b{G,L}: step 159, state heads and KV blocks go down by a table in answers the model writes, joint159.py on one GPU; settings and output places of run152.sh; then mk159.py check. A complete spec is not run again
#  s159 = smoke, 10 rows: s159 (joint159.py, all checks on), s159o (joint144.py, the same rows as arm JK), then check + same -> s159 SMOKE PASS / FAIL
#  kernels are those of run158.sh / run144.sh, so their Triton caches are used (else about 5 min to compile on a card)
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1; unset J157_CRC
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; *) return 3;; esac; }
run() { local j=$1 o=$O/${1#b}.jsonl p D=$2 T=$3; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d['plan2'],d['cmp2'])")) || { echo "$j FAIL: no spec"; return 1; }
 [ $o.j107.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log && { echo "$j complete, kept"; return 0; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]} TRITON_CACHE_DIR=/tmp/triton_${T}_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; [ -n "$E168_PLAN" ] && [ -n "$E194_PLANB" ] || return 3
 python -u $C/$D --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[s158\] [^r]\|^\[j107\] [^r]\|^\[two139u\]\|^\[j144\]\|br185\] done" logs/$j.log | cut -c1-1500; echo "$j ok"; } || { grep "^\[s158\]\|^\[j107\]\|^\[two139u\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s159) b=0; J115_CHK=1 run s159 joint159.py 158_joint158 || b=1; run s159o joint144.py 144 || b=1
  python3 $C/mk159.py check s159 || b=1; python3 $C/mk144.py check s159o || b=1; python3 $C/mk159.py same || b=1; [ $b = 0 ] && echo "s159 SMOKE PASS" || { echo "s159 SMOKE FAIL"; rc=1; };;
 bd59b[GLT]_[0-9][0-9]|bd59b[GL]_[0-9][0-9][ab]|e35_d59b[GLT]) run $j joint159.py 158_joint158 && python3 $C/mk159.py check $j || rc=1;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
