#!/bin/bash
# run159m.sh f163m_NN | s163m | bd63bM_NN{,a,b} | e35_d63bM: step 159 M (middle widths) on one GPU; settings and output places of run159b.sh / run159.sh -> E-0194/b/NAME.jsonl*, log E-0191/logs/NAME.log. A complete spec is not run again
#  f163m_00..15 = price forks (given texts, joint159b.py, records of tap157.py), then mk159b.py check
#  s163m = smoke, 10 rows: s163m (joint159m.py, checks on), s159 on joint159.py if this machine has no complete output of it, then mk159m.py check + same -> S163M SMOKE PASS / FAIL
#  bd63bM = answers the model writes on N8 (joint159m.py), then mk159m.py check
# Kernels: a card without a compiled cache copies one of another card (same kind of card, same code), else about 4 min to compile
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1; unset J157_CRC
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; *) return 3;; esac; }
run() { local j=$1 o=$O/${1#b}.jsonl p D=$2 T=$3 z=$4 q t=${CUDA_VISIBLE_DEVICES:-0}; [ $o.$z.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log && { echo "$j complete, kept"; return 0; }
 p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d['plan2'],d['cmp2'])")) || { echo "$j FAIL: no spec"; return 1; }
 q=/tmp/triton_${T}_${p[1]}_${p[3]}; if [ ! -d ${q}_$t ]; then for s in ${q}_[0-9]*; do [ -d $s ] && { cp -r $s ${q}_$t.new$$ && mv ${q}_$t.new$$ ${q}_$t; break; }; done; fi
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]} TRITON_CACHE_DIR=${q}_$t; [ -n "$E168_PLAN" ] && [ -n "$E194_PLANB" ] || return 3
 python -u $C/$D --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[r157\]\|^\[s15[89]\] [^r]\|^\[j107\] [^r]\|^\[two139u\]\|^\[j144\]\|br185\] done" logs/$j.log | cut -c1-1500; echo "$j ok"; } || { grep "^\[r157\]\|^\[s15[89]\]\|^\[j107\]\|^\[two139u\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 f163m_[0-9][0-9]) run $j joint159b.py 159b_joint159b s159 && python3 $C/mk159b.py check $j || rc=1;;
 s163m) b=0; J115_CHK=1 run s163m joint159m.py 159b_joint159b s159 || b=1; J115_CHK=1 run s159 joint159.py 158_joint158 s158 || b=1
  python3 $C/mk159m.py check s163m || b=1; python3 $C/mk159m.py same || b=1; [ $b = 0 ] && echo "S163M SMOKE PASS" || { echo "S163M SMOKE FAIL"; rc=1; };;
 bd63bM_[0-9][0-9]|bd63bM_[0-9][0-9][ab]|e35_d63bM) run $j joint159m.py 159b_joint159b s159 && python3 $C/mk159m.py check $j || rc=1;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
