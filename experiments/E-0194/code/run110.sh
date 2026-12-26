#!/bin/bash
# run103r.sh n103_s | n103_{HX1017,A2,DB7,S59b,G59b,U2,U3,U4}[_i] ...: step 103, joint panel, panel103.py on ONE GPU; plan and constants are read from the spec -> E-0194/b/NAME.jsonl.n103.npz (only written when every check passes), log E-0191/logs/NAME.log
#  n103_s = smoke, 2 texts of unequal prompts, every KV choice + the null lane, s 512 and 1,024. PASS / FAIL lines: (1) the driver's own checks, null lane = F bit for bit; (2) n103_t: the same switches as rows of their own under dyn106.py (nothing copied between rows): log-probabilities identical;
#  (3) n103_a, no graph: attention output of every lane against a dense softmax over the stored K and V, so K-only and V-only are read at their own widths
#  E-0194/code is NOT on PYTHONPATH
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { local j=$1 p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'])")) || return 1
 case ${p[1]} in HX1017) export E168_PLAN=$A/E-0183/plans/HX1017.pt;; DB7) export E168_PLAN=$A/E-0189/plans/DB7.pt;; A2|S59b|G59b|U2|U3|U4|U4S|U4R|U6|G7|I7|H7|H7g|G8|H8|H8g) export E168_PLAN=$A/E-0194/${p[1]}.pt;; *) return 3;; esac
 [ -f $E168_PLAN ] && [ -f out/coef/${p[2]}_cmp.npz ] || { echo "$j: plan or constants missing here"; return 4; }
 export E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_103_${p[1]}_${CUDA_VISIBLE_DEVICES:-0}
 "$@" --spec specs/$j.json --out $O/$j.jsonl > logs/$j.log 2>&1 && { grep "^\[n103\] [^r]\|^\[dyn106\] [^r]\|br185\] done" logs/$j.log | cut -c1-600; echo "$j ok"; } || { grep "^\[n103\]\|^\[dyn106\]" logs/$j.log | tail -n 5 | cut -c1-600; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 n103_s) run n103_s python -u $C/panel103.py --stat-from 100000 || exit 1; run n103_t python -u $C/dyn106.py --stat-from 100000 || exit 1
  python3 - $O/n103_s.jsonl $O/n103_t.jsonl <<'P' || rc=1
import json,sys
a,b=([json.loads(l) for l in open(f)] for f in sys.argv[1:]);L={(x['group'],x['meta']['lane']):x for x in a};bad=0
for y in b:
    k,s=y['meta']['lane'],y['meta']['s'];x=L[y['group'],k];p=len(x['prompt_ids']);i,j=(s-p,s-p+512) if s else (0,1536-p);u,v=x['st'][i:j],y['st'][i:j];n=sum(c!=d for c,d in zip(u,v));ok=len(u)==len(v)==j-i and n==0 and x['gen']==y['gen'];bad+=not ok
    print(f'{y["group"]} lane {k} at s {s or "never"}: against its own row under dyn106.py, {len(u)} steps, with other log-probabilities (4 decimals) {n}','PASS' if ok else 'FAIL')
sys.exit(bad>0)
P
  P103_ATT=1 run n103_a python -u $C/panel103.py --no-graph --stat-from 100000 || exit 1;;
 *) run $j python -u $C/panel103.py || rc=1;; esac; done; [ $rc = 0 ] && echo "run103r PASS" || echo "run103r FAIL"; exit $rc
