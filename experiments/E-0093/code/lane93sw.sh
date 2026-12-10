#!/bin/bash
# E-0093 step 14 lane (one detached job, GPU 4 under the mkdir lock results/logs/gpu4.lock taken by exec_13; released at exit):
# unit93w4 (GPU) -> accept93sw knap5.155 and w4kv2 (1,024 tokens, B 1 / 8 / 24 / 128) -> bench93sw sw vs sp3 on both cfgs at 16K,
# B 24 / 64 / 128, profiled. Outputs results/s14/. Exit code 0 only if every step passed.
E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; O=$E93/results/s14; LK=$E93/results/logs
trap "rmdir $LK/gpu4.lock" EXIT
export CUDA_VISIBLE_DEVICES=4
cd /SSD/actquant_rloop/work/search_tf5; source $E93/code/env.sh; export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0093/triton14
rc=0
timeout 900 python -u $E93/code/unit93w4.py $O/unit_gpu.json || { echo "lane93sw: unit FAILED"; exit 2; }
for c in knap5.155 w4kv2; do
  timeout 5400 python -u $E93/code/accept93sw.py --cfg $c --Bs 1,8,24,128 --ntok 1024 --out $O || rc=1; echo "lane93sw: accept $c rc $rc $(date -Is)"
done
for c in sw:knap5.155 sp3:knap5.155 sw:w4kv2 sp3:w4kv2; do
  timeout 2400 python -u $E93/code/bench93sw.py --cell $c --Bs 24,64,128 --ctx 16384 --prof 1 --out $O/bench_${c/:/_}.json || rc=1; echo "lane93sw: bench $c rc $rc $(date -Is)"
done
exit $rc
