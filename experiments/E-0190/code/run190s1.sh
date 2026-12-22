#!/bin/bash
# run190s1.sh BATCH...: E-0190 stage 1 batches (cwd /SSD/actquant_rloop/E-0190, started by sjobcmd190.sh, which sources env187.sh). HX1017 + quad engine, graph mode, 48 row slots.
# 00 .. 10 = RSR + FLIP (+ 2 HX rows), driver br190.py; b00 .. b04 = BDR, driver br190b.py. "smoke" / "bsmoke" also run the control that must equal HX (lam = 0 / eps_B = inf) and print the smoke
# checks. Output out/s1/s1_BATCH.jsonl (+ .rsr.npz), logs/s1_BATCH.log
set -u; cd /SSD/actquant_rloop/E-0190; mkdir -p out/s1; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; export E93_MF=48
go() { D=br190.py; [ "${1#b}" = "$1" ] || D=br190b.py; env $3 python -u $C/$D --spec specs/s1_$1.json --out out/s1/s1_$2.jsonl > logs/s1_$2.log 2>&1 || { tail -15 logs/s1_$2.log; exit 1; }; grep -a "^\[br190\] [rb]" logs/s1_$2.log | grep -v "\] row "; echo "$2 ok"; }
for b in "$@"; do go $b $b "E190_LAM=32 E190_EPS=0.2"
  if [ $b = smoke ]; then go smoke smoke_lam0 E190_LAM=0; python -u $C/check190s1.py out/s1/s1_smoke.jsonl out/s1/s1_smoke_lam0.jsonl || exit 1; fi
  if [ $b = bsmoke ]; then go bsmoke bsmoke_inf E190_EPS=inf; python -u $C/check190s1b.py out/s1/s1_bsmoke.jsonl out/s1/s1_bsmoke_inf.jsonl || exit 1; fi; done
