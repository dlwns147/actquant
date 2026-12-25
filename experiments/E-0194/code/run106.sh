#!/bin/bash
# run106.sh s106 | bd6{ST,KO,JS,JP,PO,JA,KF}_{00..07} | e35_d6ARM | d106_ARM_{i} ...: step 106, dyn106.py on one GPU, settings of run194c0.sh; plan and constants are read from the spec -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log
#  s106 = smoke (4 rows of one text: JS and KO with early switches, no switch, static KV 2 bit; 1,200 tokens), then the plain cmp191.py on the same batch with KV 3 bit (s106h) and KV 2 bit (s106t: brj190.py, prompt E169_KVW=2): tokens and log-probabilities of row 2 / row 3 must be identical
#  E-0194/code is NOT on PYTHONPATH: its score98.py (step 98) hides the engine's score98.py
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}
run() { local j=$1 o=$O/${1#b}.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d.get('cmp','HX1017_u2'))")) || return 1
 case ${p[1]} in HX1017) export E168_PLAN=$A/E-0183/plans/HX1017.pt;; DB7) export E168_PLAN=$A/E-0189/plans/DB7.pt;; A2) export E168_PLAN=$A/E-0194/A2.pt;; *) return 3;; esac
 export E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_106_${p[1]}_${CUDA_VISIBLE_DEVICES:-0}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[dyn106\] [^r]\|br185\] done" logs/$j.log | cut -c1-600; echo "$j ok"; } || { grep "^\[dyn106\]" logs/$j.log | tail -n 4 | cut -c1-600; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s106) run s106 python -u $C/dyn106.py --stat-from 100000 && run s106h python -u $X/E-0191/code/cmp191.py --stat-from 100000 && E190_KV=U2 E190_ARM=rsr E169_KVW=2 run s106t python -u -c "import cmp191,brj190;brj190.BR.main()" --stat-from 100000 || exit 1
  grep "^\[dyn106\] row" logs/s106.log | cut -c1-300; python3 - $O/s106.jsonl $O/s106h.jsonl $O/s106t.jsonl <<'P' || exit 1
import json,sys
a,h,t=([json.loads(l) for l in open(f)] for f in sys.argv[1:]);bad=0
for i,b,s in((2,h,'no switch, KV 3 bit'),(3,t,'static KV 2 bit')):
    x,y=a[i],b[i];n=sum(u!=v for u,v in zip(x['st'],y['st']));ok=x['gen']==y['gen'] and len(x['st'])==len(y['st'])>200 and n==0;bad+=not ok;print(f'{s}: against the plain deployed driver, tokens equal {x["gen"]==y["gen"]}, steps {len(x["st"])}, with other log-probabilities (4 decimals) {n}','PASS' if ok else 'FAIL')
sys.exit(bad>0)
P
 ;; *) run $j python -u $C/dyn106.py || rc=1;; esac; done; exit $rc
