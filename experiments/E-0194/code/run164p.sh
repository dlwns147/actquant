#!/bin/bash
# run164p.sh unit164p | smoke164p | NAME: step 164 on the packed KV store with a width a KV unit (pkv164.py), one GPU, body for gs14b.sh; settings and output places of run164.sh
#  unit164p   gpu164p.py (the first start on a node builds the kernel, about 3 min) -> 'gpu164p PASS' / 'FAIL'
#  smoke164p  spec s164p (14 rows, given texts to 1,800 tokens): s164pr BF16 store | s164p packed store, all checks -> mk164.py check, smoke164p.py -> 's164p SMOKE PASS' / 'FAIL'
#  NAME       spec specs/NAME.json with joint164.py on the packed store -> b/NAME_pk.jsonl (TAP=1: given texts, records of tap157.py)
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; nvidia-smi -L | head -1
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1; unset J157_CRC
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; A2) echo $A/E-0194/A2.pt;; *) return 3;; esac; }
envs() { p=($(python3 -c "import json;d=json.load(open('specs/$1.json'));print(len(d['rows']),d['plan'],d['cmp'],d['plan2'],d['cmp2'])")) || { echo "$1: no spec"; return 1; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]} TRITON_CACHE_DIR=/tmp/triton_164_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; [ -n "$E168_PLAN" ] && [ -n "$E194_PLANB" ]; }
run() { local n=$1 s=$2; shift 2; envs $s || return 3; python -u $C/joint164p.py --base joint164.py "$@" --spec specs/$s.json --out $O/$n.jsonl > logs/$n.log 2>&1 && { grep "^\[p163\]\|^\[pkv164\]\|^\[r157\]\|^\[j107\] [^r]\|br185\] done" logs/$n.log | cut -c1-900; echo "$n ok"; } || { tail -n 15 logs/$n.log | cut -c1-500; echo "$n FAIL"; return 1; }; }
case $1 in
 unit164p) envs s164p || exit 3; python -u $C/gpu164p.py 2>&1 | grep -v "^\[d170\]\|^\[ls126\]\|FutureWarning" | cut -c1-900 | tee logs/unit164p.log; tail -n 1 logs/unit164p.log | grep -q "^gpu164p PASS" || { echo "gpu164p FAIL"; exit 1; };;
 smoke164p) b=0; cp specs/s164p.json specs/s164pr.json; export J157_CRC=1; PKV164=0 run s164pr s164pr --tap || b=1; PKV164=1 J115_CHK=1 run s164p s164p --tap || b=1; unset J157_CRC
  [ $b = 0 ] && { python3 $C/mk164.py check s164p s164pr || b=1; python3 $C/smoke164p.py $O/s164pr.jsonl $O/s164p.jsonl || b=1; }; { [ $b = 0 ] && echo "s164p SMOKE PASS" || echo "s164p SMOKE FAIL"; } | tee logs/smoke164p.log; exit $b;;
 *) run $1_pk $1 ${TAP:+--tap} || exit 1;;
esac
