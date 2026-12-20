#!/bin/bash
# f5worker.sh GPU : claim jobs from the frozen F5 list (mkdir lock), start only when the GPU shows < 100 MiB
G=$1; R=/SSD/actquant_rloop/E-0181; cd $R; O=$R/f5/out; mkdir -p $O $R/f5/lock
MATH=/SSD/actquant_rloop/E-0178/conf/math730.json; ZEB=/SSD/actquant_rloop/E-0169/p3/items_final/ZEBRA_MANIFEST169.json
PLAN=/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt
for J in r2h:math:1 quad:math:1 r2h:zebra:1 quad:zebra:1 r2h:math:2 quad:math:2 r2h:zebra:2 quad:zebra:2; do
  IFS=: read ARM TASK S <<< "$J"; N=${ARM}_${TASK}_s$S
  mkdir $R/f5/lock/$N 2>/dev/null || continue
  while [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -ge 100 ]; do sleep 30; done
  [ $TASK = math ] && IT=$MATH || IT=$ZEB
  if [ $ARM = r2h ]; then ENG=eng_R2H; export E181_CODEC=r2h; else ENG=eng; unset E181_CODEC; fi
  echo "$(date -u +%FT%TZ) start $N gpu $G" >> $R/f5/f5.log
  GPU=$G bash code/stages/serve181.sh $N $ENG $PLAN $TASK $((162000+S)) $IT $O
  echo "$(date -u +%FT%TZ) done $N gpu $G rc $?" >> $R/f5/f5.log
done
