#!/bin/bash
# run159b.sh law | lawfit | s159b | NAME ...: step 159 B, middle widths, on one GPU; settings and output places of run158.sh / run153.sh -> E-0194/b/NAME.jsonl*, log E-0191/logs/NAME.log. A complete spec is not run again
#  law    = law check on the 16 unused texts: s159lU6v, s159lU4v, s159lhv (law159b.py), then con159b.py law -> S159B LAW PASS / FAIL
#           with gs14b.sh give 's159lU6v s159lU4v s159lhv law': it brings back the outputs by name
#  lawfit = the two middle widths on the 16 fit texts (s159lU6, s159lU4): only needed for con159b.py refit after a FAIL; then LAWC=h2 run159b.sh law
#  s159b  = smoke: s159b (joint159b.py, checks on) + s159bo (joint158.py, unchanged), then mk159b.py check + same -> S159B SMOKE PASS / FAIL
#  any other *159* NAME: a spec of Tab rows with 'mid'; J157_CRC=1 and J115_CHK=1 from outside switch the crc records and the checks on
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1
pt() { case $1 in U8|U6|U4) echo $A/E-0194/$1.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; *) return 3;; esac; }
run() { local j=$1 o=$O/$1.jsonl p D=$2 z=$3; shift 3; [ $o$z -nt specs/$j.json ] && grep -q "^${j} complete" logs/$j.log && { echo "$j complete, kept"; return 0; }
 p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d.get('plan2','-'),d.get('cmp2','-'))")) || { echo "$j FAIL: no spec"; return 1; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_159b_${D%.py}_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; [ -n "$E168_PLAN" ] || return 3; unset E194_PLANB E194_CMPB; [ ${p[3]} = - ] || export E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]}
 python -u $C/$D "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[r157\]\|^\[s15[89]\] [^r]\|^\[j107\] [^r]\|^\[two139u\]\|^\[law149\]\|^\[brn11\]\|br185\] done" logs/$j.log | cut -c1-1500; echo "$j complete" >> logs/$j.log; echo "$j ok"; } || { grep "^\[r157\]\|^\[s15[89]\]\|^\[j107\]\|^\[two139u\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
law() { E191_EVERY=8 run $1 law159b.py .gain.npz; }
for j in "$@"; do case $j in
 law) m=${LAWC:-h}; n=; [ $m = h ] || n=$m; b=0; for q in s159lU6${n}v s159lU4${n}v s159lhv; do law $q || b=1; done; [ $b = 0 ] && python3 $C/con159b.py law v $m || rc=1;;
 lawfit) for q in s159lU6 s159lU4; do law $q || rc=1; done;;
 s159b) b=0; export J157_CRC=1; J115_CHK=1 run s159b joint159b.py .s159.npz || b=1; run s159bo joint158.py .s158.npz || b=1; unset J157_CRC
  python3 $C/mk159b.py check s159b || b=1; python3 $C/mk159b.py same || b=1; [ $b = 0 ] && echo "S159B SMOKE PASS" || { echo "S159B SMOKE FAIL"; rc=1; };;
 s159l*) law $j || rc=1;;
 *159*) run $j joint159b.py .s159.npz && python3 $C/mk159b.py check $j || rc=1;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
