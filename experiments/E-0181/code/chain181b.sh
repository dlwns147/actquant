#!/bin/bash
# chain181b.sh : noise-floor controls for the PoC (same items / seed / plan): H2 = quad with the psi table (identical codec, fp rounding differs in ~2 % of O' columns), R2G = same codec as R2H, other compile
R=/SSD/actquant_rloop/E-0181; cd $R; export CUDA_VISIBLE_DEVICES=1
log() { echo "$(date -u +%FT%TZ) $*" >> $R/out/chain181.log; }
P=$R/poc/out; ITEMS=/SSD/actquant_rloop/E-0178/poc/math200.json; PLAN=/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt
log "chain b start"
log "poc h2tab"; E171_PT=1 bash code/stages/serve181.sh h2tab_math_s1 eng_H2 $PLAN math 162001 $ITEMS $P; log "poc h2tab rc $?"
log "poc r2g"; bash code/stages/serve181.sh r2g_math_s1 eng_R2G $PLAN math 162001 $ITEMS $P; log "poc r2g rc $?"
log "chain b done"
