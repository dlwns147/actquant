#!/bin/bash
# run105b.sh (= run105.sh, j105_s keeps its per-step log-probabilities, which replay mode drops, so that the comparison has something to compare) j105_s | j105_0 | j105_1 | s105g | bJ{E,T,S,K}_{00..07} | d105_{E,T,S,K}_{i} ...: step 105, joint105.py on one GPU, settings of run104.sh -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log.
#  j105_s = smoke (1 text, 5 rows, to 3,968 tokens), then the plain drivers on the same batch: row E against br184b.py (exact FP32 state, KV 3 bit, prompt too: all rows kind F), row St against cmp191.py + brj190.py with KV 2 bit (E190_KV=U2, prompt E169_KVW=2, all rows rsr): log-probabilities must be identical.
#  E-0194/code is NOT on PYTHONPATH: its score98.py (step 98) hides the engine's score98.py
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_105_${CUDA_VISIBLE_DEVICES:-0} E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2
run() { local j=$1 o=$O/${1#b}.jsonl; shift; export E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/$j.json'))['rows']))"); "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 || { grep "j105\]" logs/$j.log | tail -n 8 | cut -c1-600; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; exit 1; }; grep "j105\] [^r]\|cmp191\]\|brj190\]\|br18[45]\] done" logs/$j.log | cut -c1-500; echo "$j ok"; }
for j in "$@"; do case $j in
 j105_s) run j105_s python -u $C/joint105.py --stat-from 100000; E170_DM=0 run j105_e python -u $X/E-0187/code/br184b.py --stat-from 100000
  E190_KV=U2 E190_ARM=rsr E169_KVW=2 run j105_t python -u -c "import cmp191,brj190;brj190.BR.main()" --stat-from 100000
  python3 - $O/j105_s.jsonl $O/j105_e.jsonl $O/j105_t.jsonl <<'P' || exit 1
import json,sys
a,e,t=([json.loads(l) for l in open(f)] for f in sys.argv[1:]);bad=0
for arm,b in(('E',e),('St',t)):
    i=next(i for i,x in enumerate(a) if x['meta']['j']==arm);x,y=a[i],b[i];n=sum(u[:4]!=v[:4] for u,v in zip(x['st'],y['st']));ok=x['gen']==y['gen'] and len(x['st'])==len(y['st'])>3000 and n==0;bad+=not ok
    print(arm,'against the plain driver: steps',len(x['st']),len(y['st']),'with other log-probabilities (own token, </think>, <|im_end|>, entropy, 4 decimals)',n,'PASS' if ok else 'FAIL')
sys.exit(bad>0)
P
 ;; *) run $j python -u $C/joint105.py;; esac; done
