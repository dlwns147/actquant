#!/bin/bash
# run164.sh s164 | f164_NN | f164h_NN | bd64{b,c}ARM_NN | e35_d64{b,c}ARM ..: step 164, joint164.py (run161.sh's driver with a KV width per KV head) on one GPU; settings and output places of run161.sh; then mk164.py check. A complete spec is not run again
#  s164 = smoke, 16 rows, all checks and code records on: s164 (joint164.py), s164o (joint161.py, unit rows as R), check + same -> s164 SMOKE PASS / FAIL
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1; unset J157_CRC
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; A2) echo $A/E-0194/A2.pt;; *) return 3;; esac; }
run() { local j=$1 o=$O/${1#b}.jsonl p D=$2 T=$3 k=$4; shift 4; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d['plan2'],d['cmp2'])")) || { echo "$j FAIL: no spec"; return 1; }
 [ $o.$k.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log && { echo "$j complete, kept"; return 0; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]} TRITON_CACHE_DIR=/tmp/triton_${T}_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; [ -n "$E168_PLAN" ] && [ -n "$E194_PLANB" ] || { echo "$j FAIL: plan"; return 3; }
 python -u $C/$D "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[r157\]\|^\[s158\] [^r]\|^\[j107\] [^r]\|^\[two139u\]\|^\[j144\]\|^\[j149\]\|br185\] done" logs/$j.log | cut -c1-1500; echo "$j ok"; } || { grep "^\[r157\]\|^\[s158\]\|^\[j107\]\|^\[j149\]\|^\[two139u\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s164) b=0; export J157_CRC=1; J115_CHK=1 run s164 joint164.py 164 r157 --tap || b=1; run s164o joint161.py 161 r157 --tap || b=1; unset J157_CRC
  python3 $C/mk164.py check s164 s164o || b=1; python3 $C/mk164.py same || b=1; [ $b = 0 ] && echo "s164 SMOKE PASS" || { echo "s164 SMOKE FAIL"; rc=1; };;
 f164_[0-9][0-9]|f164h_[0-9][0-9]) run $j joint164.py 164 r157 --tap && python3 $C/mk164.py check $j || rc=1;;
 bd64[bc][A-Z]_[0-9][0-9]|e35_d64[bc][A-Z]) run $j joint164.py 164 j107 && python3 $C/main164.py check $j || rc=1;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
