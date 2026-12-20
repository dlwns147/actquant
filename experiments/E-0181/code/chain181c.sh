#!/bin/bash
# chain181c.sh : extended paired set (not part of the frozen rule): R2H on the 730 MATH items E-0178's confirmation used (seed 162001), paired with E-0178 conf hx_math_s1 rows (same engine settings; qre showed the PoC baseline reproduces exactly)
R=/SSD/actquant_rloop/E-0181; cd $R; export CUDA_VISIBLE_DEVICES=1
log() { echo "$(date -u +%FT%TZ) $*" >> $R/out/chain181.log; }
while ! grep -q "chain b done" $R/out/chain181.log; do sleep 30; done
P=$R/poc730/out; mkdir -p $P; ITEMS=/SSD/actquant_rloop/E-0178/conf/math730.json; PLAN=/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt
log "chain c start"; log "poc730 r2h"; bash code/stages/serve181.sh r2h_math_s1 eng_R2H $PLAN math 162001 $ITEMS $P; log "poc730 r2h rc $?"; log "chain c done"
