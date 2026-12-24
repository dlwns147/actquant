#!/bin/bash
# run194answ.sh K [MODE]: real plan switch at </think>, A = F1 + F1u -> B = A2 + A2 (sw194.py; specs mk194sw.py). K = 0..7: specs/ansW_K.json -> E-0194/b/ansW_K.jsonl
#  run194answ.sh s smokecopy   ansW_s0 through plain cmp191.py, ansW_s1 through sw194.py with B = A and copied codes: tokens and log-probs must be identical (PASS / FAIL)
#  run194answ.sh s smokesw     ansW_s1 with the real B: re-encode errors and all run-time checks
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; K=${1:?K}; M=${2:-normal}
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194k E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u E194_COPY=0
run() { # driver spec out log
  export E93_MF=$(python3 -c "import json;print(len(json.load(open('$2'))['rows']))"); python -u $1 --spec $2 --out $3 > $4 2>&1 || { tail -n 15 $4 | cut -c1-500; echo "FAIL: $1 $2"; exit 1; }; grep "sw194\]\|cmp191\]\|br190\] rsr\|br185\] done" $4 | cut -c1-400; }
SW=$C/E-0194/code/sw194.py; B=$A/E-0194/b
case $M in
normal) case $K in [0-7]) ;; *) echo "K = 0..7"; exit 3;; esac; export E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2; run $SW specs/ansW_$K.json $B/ansW_$K.jsonl logs/ansW_$K.log;;
smokesw) export E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2; run $SW specs/ansW_s1.json $B/ansW_smokesw.jsonl logs/ansW_smokesw.log;;
smokecopy) run $C/E-0191/code/cmp191.py specs/ansW_s0.json $B/ansW_smoke0.jsonl logs/ansW_smoke0.log; export E194_PLANB=$E168_PLAN E194_CMPB=$E191_CMP E194_COPY=1; run $SW specs/ansW_s1.json $B/ansW_smokecopy.jsonl logs/ansW_smokecopy.log
  python3 - $B/ansW_smoke0.jsonl $B/ansW_smokecopy.jsonl <<'P' || exit 1
import json,sys
a,b=([json.loads(l) for l in open(f)] for f in sys.argv[1:]);ok=len(a)==len(b)>0
for x,y in zip(a,b):
    t=x['t_b'];n=next((i for i,(u,v) in enumerate(zip(x['gen'],y['gen'])) if u!=v),None);d=[i for i,(u,v) in enumerate(zip(x['st'],y['st'])) if u!=v];e=x['rid']==y['rid'] and x['gen']==y['gen'] and x['st']==y['st'] and len(x['gen'])>t and len(x['st'])>16;ok&=e
    print(x['rid'],'switch at',t,'tokens',len(x['gen']),len(y['gen']),'free',len(x['gen'])-t,'first token that differs',n,'steps with other log-probs',len(d),'first',d[0]+x['stat_from'] if d else None,'same' if e else 'DIFFERENT')
print('smokecopy','PASS' if ok else 'FAIL');sys.exit(not ok)
P
  ;;
*) exit 3;; esac
echo ok
