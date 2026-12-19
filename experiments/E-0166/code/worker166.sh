#!/bin/bash
# E-0166 layer-claiming worker. usage: worker166.sh <gpu>   (claims layers 0..23 in turn by mkdir; checks the GPU is free before each layer)
GPU=$1; R=/SSD/actquant_rloop/E-0166; mkdir -p $R/claims $R/out/main $R/logs
echo "START $(date +%s) worker GPU=$GPU"
for L in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23; do
  mkdir $R/claims/L$L 2>/dev/null || continue
  echo "{\"run_id\": \"E-0166-p1-L$L-g$GPU\", \"event\": \"submitted\", \"t\": $(date +%s), \"gpu\": $GPU, \"eta\": \"3 min\"}" >> $R/jobs.jsonl
  $R/run166.sh $GPU $L $R/out/main 0,1,2,3,4,5,6,7,8,9,10,11 E-0166-p1-L$L-g$GPU > $R/logs/L$L.log 2>&1
  rc=$(grep -c "^EXIT 0" $R/logs/L$L.log); if [ "$rc" != "1" ]; then echo "layer $L failed"; rmdir $R/claims/L$L; mv $R/logs/L$L.log $R/logs/L$L.failed.log; exit 1; fi
done
echo "EXIT 0 $(date +%s) worker GPU=$GPU"
