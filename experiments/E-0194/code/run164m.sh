#!/bin/bash
# run164m.sh law | s164m | f164m_NN | bd64{b,c}ARM_NN | e35_d64{b,c}ARM ..: step 164 M (middle widths 6, 4 of single state heads for A2, driver joint164m.py) on one GPU; settings and output places of run164.sh
#  law    = law of U6a, U4a and of A2 without loss on 16 texts no constant was fitted on (s164lU6v, s164lU4v, s164lAv; law159b.py), then con164m.py law -> S164M LAW PASS / FAIL. One of the three alone: its name
#  s164m  = smoke, 16 rows, all checks and code records on: s164m (joint164m.py) + s164mo (joint164.py), check + same -> s164m SMOKE PASS / FAIL
#  bd64.. = main specs: joint164m.py if the spec has middle widths, else joint164.py
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1; unset J157_CRC
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; U6|U4|A2) echo $A/E-0194/$1.pt;; *) return 3;; esac; }
run() { local j=$1 o=$O/${1#b}.jsonl p D=$2 T=$3 k=$4; shift 4; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d['plan2'],d['cmp2'])")) || { echo "$j FAIL: no spec"; return 1; }
 [ $o.$k.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log && { echo "$j complete, kept"; return 0; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]} TRITON_CACHE_DIR=/tmp/triton_${T}_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; [ -n "$E168_PLAN" ] && [ -n "$E194_PLANB" ] || { echo "$j FAIL: plan"; return 3; }
 python -u $C/$D "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[r157\]\|^\[s158\] [^r]\|^\[j107\] [^r]\|^\[two139u\]\|^\[j144\]\|^\[j149\]\|br185\] done" logs/$j.log | cut -c1-1500; echo "$j ok"; } || { grep "^\[r157\]\|^\[s158\]\|^\[j107\]\|^\[j149\]\|^\[two139u\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
law() ( local j=$1 o=$O/$1.jsonl p; [ $o.gain.npz -nt specs/$j.json ] && grep -q "^$j complete" logs/$j.log && { echo "$j complete, kept"; return 0; }
 p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'])")) || return 1
 unset E194_PLANB E194_CMPB; export E191_EVERY=8 E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_164ml_${p[1]}_${CUDA_VISIBLE_DEVICES:-0}
 python -u $C/law159b.py --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[law149\]\|^\[brn11\]\|br185\] done" logs/$j.log | cut -c1-900; echo "$j complete" >> logs/$j.log; echo "$j ok"; } || { tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; )
for j in "$@"; do case $j in
 law) b=0; for q in s164lU6v s164lU4v s164lAv; do law $q || b=1; done; [ $b = 0 ] && python3 $C/con164m.py law || rc=1;;
 s164l*v) law $j || rc=1;;
 s164m) b=0; export J157_CRC=1; J115_CHK=1 run s164m joint164m.py 164m r157 --tap || b=1; run s164mo joint164.py 164 r157 --tap || b=1; unset J157_CRC
  python3 $C/mk164m.py check s164m s164mo || b=1; python3 $C/mk164m.py same || b=1; [ $b = 0 ] && echo "s164m SMOKE PASS" || { echo "s164m SMOKE FAIL"; rc=1; };;
 f164m_[0-9][0-9]) run $j joint164m.py 164m r157 --tap && python3 $C/mk164m.py check $j || rc=1;;
 bd64[bc][A-Z]_[0-9][0-9]|e35_d64[bc][A-Z]) m=$(python3 -c "import json;print('m' if json.load(open('specs/$j.json')).get('mid') else '')"); run $j joint164$m.py 164$m j107 && python3 $C/main164.py check $j || rc=1;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
