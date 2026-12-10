#!/bin/bash
# E-0093 step 10 lane (GPU from G_ASSIGNED): accept93sp knap5.155 + grid5.155 (1,024 tokens, B 1/8/24/128), then bench93sp at B 24/64, 16K.
cd /SSD/actquant_rloop/work/search_tf5; source /SSD/actquant_rloop/work/rloop/experiments/E-0093/code/env.sh
O=$E93/results/s10; export CUDA_VISIBLE_DEVICES=$G_ASSIGNED; rc=0
for c in knap5.155 grid5.155; do timeout 3000 python -u $E93/code/accept93sp.py --cfg $c --Bs 1,8,24,128 --out $O || rc=1; echo "lane93sp: accept $c rc $rc $(date -Is)"; done
for c in sp:knap5.155 sp:grid5.155 e93s:w4kv2; do timeout 1800 python -u $E93/code/bench93sp.py --cell $c --Bs 24,64 --ctx 16384 --prof 1 --out $O/bench_${c/:/_}.json || rc=1; echo "lane93sp: bench $c rc $rc $(date -Is)"; done
exit $rc
