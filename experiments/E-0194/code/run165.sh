#!/bin/bash
# run165.sh bd50cJC_NN | e35_d50cJC[1]: step 150a, ceiling arm JC: ref144.py (not edited) on one GPU, settings and output places of run144.sh -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log; then mk165.py check. A complete spec is not run again. L40S only. No smoke of its own: s144 (r1797) covers it
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1
for f in 00 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15; do [ -f $O/d40cK_$f.jsonl.j107.npz ] || { echo "arm K as run is missing here: d40cK_$f.jsonl.j107.npz (the check needs it); nothing started"; exit 4; }; done
run() { local j=$1 o=$O/${1#b}.jsonl p; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'])")) || { echo "$j FAIL: no spec"; return 1; }
 [ "${p[1]} ${p[2]}" = "U8 U8h" ] || { echo "$j FAIL: plan ${p[1]} ${p[2]}"; return 3; }
 unset E194_PLANB E194_CMPB; export E168_PLAN=$A/E-0194/U8.pt E93_MF=${p[0]} E191_CMP=U8h TRITON_CACHE_DIR=/tmp/triton_150_U8_${CUDA_VISIBLE_DEVICES:-0}
 python -u $C/ref144.py --stat-from 100000 --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[j107\] [^r]\|br185\] done" logs/$j.log | cut -c1-1500; echo "$j ok"; } || { grep "^\[j107\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 bd50cJC_[01][0-9]|e35_d50cJC|e35_d50cJC1) o=$O/${j#b}.jsonl
  if [ $o.j107.npz -nt specs/$j.json ] && [ -f $o.info.json ] && [ -f $o.real.npz ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log; then echo "$j complete, kept"; else run $j && python3 $C/mk165.py check $j || rc=1; fi;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
