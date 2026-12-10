#!/bin/bash
# E-0093 step 15 fix (exec_16): lane on a GIVEN GPU (PI-assigned 6 / 7; lock results/logs/gpu<G>.lock, released at exit).
#   bash lane93pg2.sh <gpu> smoke   : accept93pg on prompts 3,4 (> 128 tokens; K groups before and after the switch), check93pg -> results/s15/smoke/smoke.md
#   bash lane93pg2.sh <gpu> accept  : full acceptance (a) (b) (g) of exec_15 + check93pg -> results/s15/
#   bash lane93pg2.sh <gpu> bench   : (c) (d): bench93pg B 24 16K + bench93sw sw:w4kv2 / sw:w4kv4 -> results/s15/
G=$1; MODE=$2; E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; O=$E93/results/s15; LK=$E93/results/logs
mkdir $LK/gpu$G.lock || { echo "lane93pg2: gpu$G locked"; exit 9; }; trap "rmdir $LK/gpu$G.lock" EXIT
export CUDA_VISIBLE_DEVICES=$G; cd /SSD/actquant_rloop/work/search_tf5; source $E93/code/env.sh; export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0093/triton16_$G
rc=0
case $MODE in
 smoke)
  mkdir -p $O/smoke
  timeout 1800 python -u $E93/code/accept93pg.py --tests 3,4 --ntok 260 --M 240 --S 100 --Sa 0,100 --Bs 1,8 --nog 1 --out $O/smoke || rc=1
  python $E93/code/check93pg.py $O/smoke $O/unit_gpu.json --md $O/smoke/smoke.md || rc=3 ;;
 accept)
  timeout 5400 python -u $E93/code/accept93pg.py --ntest 8 --ntok 1024 --M 400 --S 384 --Sa 0,200 --Bs 1,8,24 --nog 2 --out $O || rc=1
  python $E93/code/check93pg.py $O || rc=1 ;;
 bench)
  timeout 2400 python -u $E93/code/bench93pg.py --out $O/bench_pg.json || rc=1; echo "lane93pg2: bench pg rc $rc $(date -Is)"
  timeout 1800 python -u $E93/code/bench93sw.py --cell sw:w4kv2 --Bs 24 --ctx 16384 --prof 1 --out $O/bench_sw_w4kv2.json || rc=1
  timeout 1800 python -u $E93/code/bench93sw.py --cell sw:w4kv4 --Bs 24 --ctx 13376,16384 --prof 1 --out $O/bench_sw_w4kv4.json || rc=1 ;;
esac
echo "lane93pg2: $MODE rc $rc $(date -Is)"; exit $rc
