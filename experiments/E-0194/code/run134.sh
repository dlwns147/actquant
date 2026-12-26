#!/bin/bash
# run132.sh = run114k.sh + plans E32, D32e, DB7 (step 132); run107.sh s107 | bd7{KB,JB}_{00..07} | e35_d7ARM | d107_ARM_{i} ...: step 107, joint114.py on one GPU, settings of run106.sh; plan and constants are read from the spec -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log
#  s107 = smoke, one text, 6 rows: KB / JB with an unreachable cap, KB / JB with a small cap (1,200 tokens), the same two with 3,300 tokens forced and 100 free; then s107h (plain deployed driver, KV 3 bit), s107n (dyn106.py, FP16 state, never switched), s107f (first tokens of rows 2 and 3 forced, then free). PASS / FAIL:
#   rows 0 and 1 = s107h / s107n and s107f = rows 2 and 3 in every token and log-probability; rows 2 and 3 = rows 0 and 1 up to their first switch and not after it; ledger, 2-bit blocks and switch counts = mk107.sim at every token
#  E-0194/code is NOT on PYTHONPATH
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}
run() { local j=$1 o=$O/${1#b}.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'])")) || { echo "$j FAIL: no spec"; return 1; }
 local pl=$A/E-0194/${p[1]}.pt; case ${p[1]} in G8|I7|E32|D32e|W32|D32);; DB7) pl=$A/E-0189/plans/DB7.pt;; HX1017) pl=$A/E-0183/plans/HX1017.pt;; *) return 3;; esac; export E168_PLAN=$pl E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_134_${p[1]}_${CUDA_VISIBLE_DEVICES:-0}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[j107\] [^r]\|br185\] done" logs/$j.log | cut -c1-700; echo "$j ok"; } || { grep "^\[j107\]" logs/$j.log | tail -n 4 | cut -c1-700; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s107) J107_CHK=1 run s107 python -u $C/joint114.py --stat-from 100000 && run s107h python -u $X/E-0191/code/cmp191.py --stat-from 100000 && run s107n python -u $C/dyn106.py --stat-from 100000 && python3 $C/mk113.py prefix && J107_CHK=1 run s107f python -u $C/joint114.py --stat-from 100000 || exit 1
  python3 $C/mk113.py check || rc=1; python3 $C/mk113.py same || rc=1; [ $rc = 0 ] && echo "s107 SMOKE PASS" || echo "s107 SMOKE FAIL"
 ;; *PB_*|*PB) run $j python -u $C/joint107.py || rc=1;; *) run $j python -u $C/joint134.py || rc=1;; esac; done; exit $rc
