#!/bin/bash
# E-0182 F3 forward probe: f3run182.sh GPU PLAN... : teacher-forced structured prefixes, quad codec (DM 1), one engine process per plan, seed irrelevant (forced).
G=$1; shift; X=/SSD/actquant_rloop/E-0182; X180=/SSD/actquant_rloop/E-0180; OUT=$X/truth/f3; mkdir -p $OUT
for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ] || { echo "GPU $G busy"; exit 9; }; sleep 3; done
source $X180/code/env170_quad.sh; export CUDA_VISIBLE_DEVICES=$G
for P in "$@"; do
  export TRITON_CACHE_DIR=$X/truth/triton_f3_${P}
  E168_PLAN=$X/plans/$P.pt E98T_MARGIN=4 E126_S=1 E126_AUTO=$X180/eng/auto159.json:auto_max E93_MF=64 python -u $X/code/run182f.py --row K3P --task math --seed 1 --name ${P} --out $OUT --items $X/truth/items_f3.json > $OUT/${P}.run.log 2>&1; echo "$P rc $?"
  rm -rf $TRITON_CACHE_DIR
done
echo F3-DONE
