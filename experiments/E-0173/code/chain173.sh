#!/bin/bash
# chain173.sh GPU MODE : MODE=qual -> wait GPU < 100 MiB x3 (20 s apart), run stages/p1all.sh (qual + replays + preflight), check every qual criterion, write out/QUALOK (or out/QUALFAIL), then scoring worker.
#                        MODE=work -> wait for out/QUALOK, then scoring worker (it checks the GPU itself before every line). STOP file /SSD/actquant_rloop/E-0173/STOP ends it. Inside aqrl_main.
G=$1; MODE=$2; X=/SSD/actquant_rloop/E-0173; cd $X; mkdir -p out p3/logs; L=$X/out/chain.log
log() { echo "$(date -Is) [$G $MODE] $*" >> $L; }
Q=$X/p3/queue/queue_score173.txt
if [ "$MODE" = qual ]; then
  n=0; while [ $n -lt 3 ]; do [ -e $X/STOP ] && { log STOP; exit 0; }; u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); if [ "$u" -lt 100 ]; then n=$((n+1)); else n=0; fi; sleep 20; done
  log "GPU $G free; start p1all"
  CUDA_VISIBLE_DEVICES=$G bash code/stages/p1all.sh > out/p1all.out 2>&1; log "p1all rc $?"
  fail() { log "STOP: $*"; echo "$*" > out/QUALFAIL; exit 1; }
  grep -q P1ALL-DONE out/p1all.out || fail "no P1ALL-DONE"
  grep -q QUAL-DONE out/qual.out || fail "no QUAL-DONE"
  grep -E '^rc [1-9]' out/qual.out && fail "qual step failed"
  grep -rq c8bd92c0 out/t_dm0.log out/t_dm0.json 2>/dev/null || fail "t_dm0 sha not c8bd92c0"
  for dm in 0 1 3 4; do grep -q 6997856 out/ledger_hx_dm$dm.json out/ledger_hx_dm$dm.log 2>/dev/null || fail "ledger dm$dm != 6997856"; done
  [ -s results/p1/ref_zebra.json ] && [ -s results/p1/ref_dsr.json ] || fail "replay output missing"
  source code/env170e.sh; python3 code/analysis173.py --selftest > out/selftest_analysis.log 2>&1 || fail "analysis selftest failed"
  touch out/QUALOK; log "qual ok"
else
  while [ ! -e out/QUALOK ]; do [ -e $X/STOP ] && { log STOP; exit 0; }; [ -e out/QUALFAIL ] && { log "qual failed; no worker"; exit 1; }; sleep 60; done
fi
bash code/queue_score170.sh $G $Q > p3/logs/worker$G.log 2>&1; log "worker rc $?"
