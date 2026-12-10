#!/bin/bash
# E-0093 step 11 lane (GPU from G_ASSIGNED): accept93sp2 knap5.155 + grid5.155 (1,024 tokens, B 1/8/24/128, long prompts), then
# bench93sp2 at B 24/64, 16K for sp2:knap5.155, sp2:grid5.155, e93s:w4kv2.
cd /SSD/actquant_rloop/work/search_tf5; source /SSD/actquant_rloop/work/rloop/experiments/E-0093/code/env.sh
O=$E93/results/s11; export CUDA_VISIBLE_DEVICES=$G_ASSIGNED; rc=0
for c in knap5.155 grid5.155; do timeout 3600 python -u $E93/code/accept93sp2.py --cfg $c --Bs 1,8,24,128 --out $O || rc=1; echo "lane93sp2: accept $c rc $rc $(date -Is)"; done
for c in sp2:knap5.155 sp2:grid5.155 e93s:w4kv2; do timeout 1800 python -u $E93/code/bench93sp2.py --cell $c --Bs 24,64 --ctx 16384 --prof 1 --out $O/bench_${c/:/_}.json || rc=1; echo "lane93sp2: bench $c rc $rc $(date -Is)"; done
exit $rc
