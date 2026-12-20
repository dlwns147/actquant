#!/bin/bash
# chain181.sh : GPU 1 only. kernel semantic check (mixed counters), engine hash, warm windows (rtn / quad / R2H, passes a, b), PoC arms (R2H, quad rerun)
R=/SSD/actquant_rloop/E-0181; cd $R; export CUDA_VISIBLE_DEVICES=1; mkdir -p out poc/out
log() { echo "$(date -u +%FT%TZ) $*" >> out/chain181.log; }
g1() { nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
[ "$(g1)" -lt 100 ] || { log "GPU 1 busy: $(g1) MiB, stop"; exit 2; }
log "start"
source code/stages/env181.sh
for ly in 5 17; do E171_PT=0 python3 -u code/chk181.py $R/code/var/PR2H.py $ly > out/chk181_L$ly.log 2>&1; log "chk L$ly: $(grep -E 'decode:|encode:' out/chk181_L$ly.log | tr '\n' ' ')"; done
for a in "r2h eng_R2H" "quad eng"; do set -- $a
  cd $R; ENGDIR=$2 E171_OPT=1 E170_DM=1 CUDA_VISIBLE_DEVICES=1 OUTN=pre181_$1.json bash code/stages/pre.sh > out/pre181_$1.log 2>&1
  python3 -c "import json;d=json.load(open('$R/out/pre181_$1.json'));print('$1', d['d170']['hash'], d['d170']['hash_calls'], round(d['sec'],1))" >> out/hash181.txt 2>&1; log "hash $1: $(tail -1 out/hash181.txt)"
done
cd $R
for p in a b; do
  for a in "rtn 0 eng" "quad 1 eng" "r2h 1 eng_R2H"; do set -- $a
    log "window $1 $p"; CUDA_VISIBLE_DEVICES=1 bash code/stages/win.sh w181_$1_$p $2 $3 1 300 > out/tp/w181_$1_$p.stage 2>&1; log "window $1 $p done: $(cat out/tp/w181_$1_$p.stage | head -1 | cut -c1-120)"
  done
done
P=$R/poc/out; ITEMS=/SSD/actquant_rloop/E-0178/poc/math200.json; PLAN=/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt
for a in "r2h eng_R2H" "qre eng"; do set -- $a
  log "poc $1"; bash code/stages/serve181.sh $1_math_s1 $2 $PLAN math 162001 $ITEMS $P; log "poc $1 rc $?"
done
log "chain done"
