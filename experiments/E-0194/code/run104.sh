#!/bin/bash
# run104.sh r104_s | r104_0 | r104_1 ...: step 104, replay104.py on one GPU. HX1017 + HX1017_u2, settings of arm H of run194b99.sh. r104_s = smoke: one text to 1,536 tokens, s 256 / 512 / 1,024 and row W0; then the plain deployed driver cmp191.py
#  on the same batch with every row P (r104_d): P's log-probabilities must be identical. r104_0, r104_1: 16 texts x 5 rows each -> E-0194/b/NAME.jsonl.r104.npz
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_104_${CUDA_VISIBLE_DEVICES:-0} E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2
run() { export E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/$2.json'))['rows']))"); python -u $1 --spec specs/$2.json --out $O/$2.jsonl ${3:-} ${4:-} > logs/$2.log 2>&1 || { grep "r104\]" logs/$2.log | tail -n 5 | cut -c1-500; tail -n 15 logs/$2.log | cut -c1-500; echo "$2 FAIL"; exit 1; }; grep "r104\] [^r]\|cmp191\]\|br185\] done" logs/$2.log | cut -c1-400; echo "$2 ok"; }
for j in "$@"; do if [ $j = r104_s ]; then run $C/E-0194/code/replay104.py r104_s --stat-from 100000; run $C/E-0191/code/cmp191.py r104_d --stat-from 100000
python3 - $O/r104_s.jsonl $O/r104_d.jsonl <<'P' || exit 1
import json,sys
a,b=([json.loads(l) for l in open(f)] for f in sys.argv[1:]);i=next(i for i,x in enumerate(a) if x['meta']['arm']=='P');x,y=a[i],b[i];n=sum(u!=v for u,v in zip(x['st'],y['st']));ok=x['gen']==y['gen'] and len(x['st'])==len(y['st'])>1000 and n==0
print('P against the plain deployed driver: steps',len(x['st']),'with other log-probabilities (own token, </think>, <|im_end|>, entropy, 4 decimals)',n,'PASS' if ok else 'FAIL');sys.exit(not ok)
P
else run $C/E-0194/code/replay104.py $j; fi; done
