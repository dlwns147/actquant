#!/bin/bash
# run149.sh s149 | s149l | s149l{f,n,g,m} | s149law | bd49{a,b}{JA,KA}_NN | e35_d49{a,b}{JA,KA}[1]: step 149, joint149.py on one GPU, settings and output places of run144.sh -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log; then mk149.py check. A complete spec is not run again
#  s149 = smoke: s149 (joint149.py, JKA and KA with A2F's law, 6 rows), s149z (joint149.py) and s149k (joint144.py) = the same rows with JK's own plan and constants -> s149 SMOKE PASS / FAIL
#  s149l = LAW CHECK: law of one write on 16 texts, law149.py: f, n (A2 with / without the loss), g, m (U8 + U8a), then s149law = the verdict (CPU; needs E-0194/b/s142lu.jsonl.gain.npz) -> S149 LAW PASS / FAIL. The four may go to four cards, s149law last
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; A2) echo $A/E-0194/A2.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; *) return 3;; esac; }
run() { local j=$1 o=$O/${1#b}.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d.get('plan2','-'),d.get('cmp2','-'))")) || { echo "$j FAIL: no spec"; return 1; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_149_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; [ -n "$E168_PLAN" ] || return 3; unset E194_PLANB E194_CMPB; [ ${p[3]} = - ] || export E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[j107\] [^r]\|^\[two139u\]\|^\[j144\]\|^\[j149\]\|^\[law149\]\|^\[brn11\]\|br185\] done" logs/$j.log | cut -c1-1500; echo "$j ok"; } || { grep "^\[j107\]\|^\[two139u\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
law() { [ -f $O/s149l$1.jsonl.gain.npz ] && [ $O/s149l$1.jsonl.gain.npz -nt specs/s149l$1.json ] && { echo "s149l$1 complete, kept"; return 0; }; E191_EVERY=8 run s149l$1 python -u $C/law149.py; }
for j in "$@"; do case $j in
 s149) b=0; J115_CHK=1 run s149 python -u $C/joint149.py --stat-from 100000 || b=1; run s149z python -u $C/joint149.py --stat-from 100000 || b=1; run s149k python -u $C/joint144.py --stat-from 100000 || b=1
  python3 $C/mk149.py check s149 s149z s149k || b=1; python3 $C/mk149.py same || b=1; [ $b = 0 ] && echo "s149 SMOKE PASS" || { echo "s149 SMOKE FAIL"; rc=1; };;
 s149l) b=0; for k in f g n m; do law $k || b=1; done; [ $b = 0 ] && python3 $C/mk149.py law || rc=1;;
 s149l[fngm]) law ${j#s149l} || rc=1;;
 s149law) python3 $C/mk149.py law || rc=1;;
 bd49[ab][JK]A_[0-9][0-9]|e35_d49[ab][JK]A|e35_d49[ab][JK]A1) o=$O/${j#b}.jsonl
  if [ $o.j107.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log; then echo "$j complete, kept"; else run $j python -u $C/joint149.py && python3 $C/mk149.py check $j || rc=1; fi;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
