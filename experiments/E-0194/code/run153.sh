#!/bin/bash
# run153.sh s153 | s153lA2r | s153ld | s153lb | s153law | bd53b{Kr,KD}_NN | e35_d53b{Kr,KD}[1]: steps 153 / 150 on one GPU, settings and output places of run149.sh -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log; then mk153.py check. A complete spec is not run again
#  s153 = smoke: s153 (joint153.py, KAr), s153z (joint153.py, cmp2r = A2), s153k (joint149.py = KA), s153d (joint153.py, KD), 6 rows each -> s153 SMOKE PASS / FAIL
#  s153lX = law of A2 + constants X under the extra loss (law149.py); s153ld / s153lb = law of DB7 + DB7_u2 with / without the doubled decay (law153.py); s153law = the verdict (CPU) -> S153 LAW PASS / FAIL
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; A2) echo $A/E-0194/A2.pt;; DB7) echo $A/E-0189/plans/DB7.pt;; *) return 3;; esac; }
run() { local j=$1 o=$O/${1#b}.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d.get('plan2','-'),d.get('cmp2','-'))")) || { echo "$j FAIL: no spec"; return 1; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_153_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; [ -n "$E168_PLAN" ] || return 3; unset E194_PLANB E194_CMPB; [ ${p[3]} = - ] || export E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[j107\] [^r]\|^\[two139u\]\|^\[j144\]\|^\[j149\]\|^\[j153\]\|^\[law149\]\|^\[law153\]\|^\[brn11\]\|br185\] done" logs/$j.log | cut -c1-1500; echo "$j ok"; } || { grep "^\[j107\]\|^\[two139u\]\|^\[j153\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
law() { local n=$1 f=$2; [ -f $O/$n.jsonl.gain.npz ] && [ $O/$n.jsonl.gain.npz -nt specs/$n.json ] && { echo "$n complete, kept"; return 0; }; E191_EVERY=8 run $n python -u $C/$f; }
for j in "$@"; do case $j in
 s153) b=0; J115_CHK=1 run s153 python -u $C/joint153.py --stat-from 100000 || b=1; run s153z python -u $C/joint153.py --stat-from 100000 || b=1; run s153k python -u $C/joint149.py --stat-from 100000 || b=1; J115_CHK=1 run s153d python -u $C/joint153.py --stat-from 100000 || b=1
  python3 $C/mk153.py check s153 s153z s153k s153d || b=1; python3 $C/mk153.py same || b=1; [ $b = 0 ] && echo "s153 SMOKE PASS" || { echo "s153 SMOKE FAIL"; rc=1; };;
 s153ld|s153lb) law $j law153.py || rc=1;;
 s153law) python3 $C/mk153.py law ${LAWC:-A2r} || rc=1;;
 s153lA2r*) law $j law149.py || rc=1;;
 bd53bK[rD]_[0-9][0-9]|e35_d53bK[rD]|e35_d53bK[rD]1) o=$O/${j#b}.jsonl
  if [ $o.j107.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log; then echo "$j complete, kept"; else run $j python -u $C/joint153.py && python3 $C/mk153.py check $j || rc=1; fi;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
