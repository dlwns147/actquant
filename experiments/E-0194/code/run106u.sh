#!/bin/bash
# run106s.sh (= run106.sh on dyn106s.py) s106p | bd6{ST,KO,JS,JP,PO,JA,KF}_{00..07} | e35_d6ARM | d106_ARM_{i} ...: step 106, dyn106s.py on one GPU, settings of run194c0.sh; plan and constants are read from the spec -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log
#  s106 = smoke (4 rows of one text: JS and KO with early switches, no switch, static KV 2 bit; 1,200 tokens), then the plain cmp191.py on the same batch with KV 3 bit (s106h) and KV 2 bit (s106t: brj190.py, prompt E169_KVW=2): tokens and log-probabilities of row 2 / row 3 must be identical
#  E-0194/code is NOT on PYTHONPATH: its score98.py (step 98) hides the engine's score98.py
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}
run() { local j=$1 o=$O/${1#b}.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d.get('cmp','HX1017_u2'))")) || return 1
 case ${p[1]} in HX1017) export E168_PLAN=$A/E-0183/plans/HX1017.pt;; DB7) export E168_PLAN=$A/E-0189/plans/DB7.pt;; A2|U4S) export E168_PLAN=$A/E-0194/${p[1]}.pt;; *) return 3;; esac
 export E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_106s_${p[1]}_${CUDA_VISIBLE_DEVICES:-0}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[dyn106\] [^r]\|br185\] done" logs/$j.log | cut -c1-600; echo "$j ok"; } || { grep "^\[dyn106\]" logs/$j.log | tail -n 4 | cut -c1-600; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s106p) run s106p python -u $C/dyn106s.py --stat-from 100000 || exit 1; python3 - $O/s106p.jsonl <<'P' || exit 1
import json,sys
a=[json.loads(l) for l in open(sys.argv[1])];bad=0
for i,j,s in((1,3,'eight times 3 = width 3'),(2,4,'eight times 2 = width 2')):
    n=sum(u!=v for u,v in zip(a[i]['st'],a[j]['st']));ok=a[i]['gen']==a[j]['gen'] and len(a[i]['st'])>200 and n==0;bad+=not ok;print(s,len(a[i]['st']),'steps, other log-probabilities',n,'PASS' if ok else 'FAIL')
print('mixed row differs from both:',a[0]['st']!=a[1]['st'] and a[0]['st']!=a[2]['st']);sys.exit(bad>0)
P
 ;;
 *) run $j python -u $C/dyn106s.py || rc=1;; esac; done; exit $rc
