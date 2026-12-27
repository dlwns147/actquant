#!/bin/bash
# run161.sh s161 | f161_NN | bd61b{G,L,T}_NN | bd61b{G,L}_NN{a,b} | e35_d61b{G,L}: step 161, joint161.py (joint158.py's driver with the last widths A2 and the extra loss of arm JKA) on one GPU; settings and output places of run149.sh / run158.sh / run159.sh; then as161.py check. A complete spec is not run again
#  s161 = smoke, 10 rows: s161 (joint161.py, all checks on), s161o (joint149.py, the same rows as arm JKA), then check + same: JKA by table = JKA of joint149.py bit for bit (same options, or the step records differ) -> s161 SMOKE PASS / FAIL
#  f161_00..16 = price forks (given texts, records of tap157.py); bd61b = answers the model writes
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1; unset J157_CRC
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; A2) echo $A/E-0194/A2.pt;; *) return 3;; esac; }
run() { local j=$1 o=$O/${1#b}.jsonl p D=$2 T=$3 k=$4; shift 4; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d['plan2'],d['cmp2'])")) || { echo "$j FAIL: no spec"; return 1; }
 [ $o.$k.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log && { echo "$j complete, kept"; return 0; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]} TRITON_CACHE_DIR=/tmp/triton_${T}_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; [ -n "$E168_PLAN" ] && [ -n "$E194_PLANB" ] || { echo "$j FAIL: plan"; return 3; }
 python -u $C/$D "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[r157\]\|^\[s158\] [^r]\|^\[j107\] [^r]\|^\[two139u\]\|^\[j144\]\|^\[j149\]\|br185\] done" logs/$j.log | cut -c1-1500; echo "$j ok"; } || { grep "^\[r157\]\|^\[s158\]\|^\[j107\]\|^\[j149\]\|^\[two139u\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s161) b=0; J115_CHK=1 run s161 joint161.py 161 j107 || b=1; run s161o joint149.py 149 j107 || b=1
  python3 $C/as161.py check s161 || b=1; python3 $C/mk149.py check s161o || b=1; python3 $C/as161.py mk159 same || b=1; [ $b = 0 ] && echo "s161 SMOKE PASS" || { echo "s161 SMOKE FAIL"; rc=1; };;
 f161_[0-9][0-9]) run $j joint161.py 161 r157 --tap && python3 $C/as161.py check $j || rc=1;;
 bd61b[GLT]_[0-9][0-9]|bd61b[GL]_[0-9][0-9][ab]|e35_d61b[GLT]) run $j joint161.py 161 j107 && python3 $C/as161.py check $j || rc=1;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
