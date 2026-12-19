source /SSD/actquant_rloop/E-0170/code/env170e.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2} E170_SKIPFREE=1
P=/SSD/actquant_rloop/E-0170; S=/SSD/actquant_rloop/E-0168/items; mkdir -p $P/preflight; Q=$P/preflight/queue_pf.txt; : > $Q
PLAN=/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt; SV=$P/code/serve170.sh; OUT=$P/preflight/score
for a in quad iid; do
  echo "${a}_pf_math $PLAN math 162001 $S/smoke_math.json $OUT 16384 $P/code/env170_$a.sh $SV" >> $Q
  echo "${a}_pf_zebra $PLAN zebra 162001 $S/smoke_zebra.json $OUT 16384 $P/code/env170_$a.sh $SV" >> $Q
  echo "${a}_pf_ruler $PLAN ruler 162001 $S/smoke_ruler.json $OUT 16384 $P/code/env170_$a.sh $SV" >> $Q
done
bash $P/code/queue_score170.sh $CUDA_VISIBLE_DEVICES $Q > $P/preflight/worker.log 2>&1
# eager (no graph) twin of the quad math line: same tokens expected
Q2=$P/preflight/queue_pf2.txt; echo "quad_pfng_math $PLAN math 162001 $S/smoke_math.json $OUT 16384 $P/code/env170_quad.sh $SV" > $Q2
E170_EXTRA=--no-graph bash $P/code/queue_score170.sh $CUDA_VISIBLE_DEVICES $Q2 > $P/preflight/worker2.log 2>&1
