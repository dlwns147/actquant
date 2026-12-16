#!/bin/bash
# E-0128 p45 worker (gs15 aqrl_main). usage: p45chain.sh <SA|SB>. Waits for a GPU in {0,1,4,5} whose claimant job (p42/p43) has ended that is < 100 MiB (twice, 20 s apart), has no queued/running worker line naming it
# (p12acc/p39run/p43acc/p44run/p42/wait4), and is not locked by the other p45 worker; then screen S45<arm> (8 items x seed 0) and accuracy P45<arm>6 (seeds 6-9, 480 rows) on that GPU.
A=$1; R=/SSD/actquant_rloop/E-0128; cd $R || exit 1; JL=$R/jobs_gs15.jsonl; mkdir -p logs
busy() { ps aux | grep -v grep | grep -E "p12acc|p39run|p43acc|p43run|p44run|p42|wait4|p41run|p37run" | grep -qE " $1( |$)"; }
# claimant of each GPU (prompt 2026-12-16: p42 on 0,1; p43 on 4(prep),5,7; p44 on 2): GPU eligible only after the claimant job has an "end" line
J12=/SSD/actquant_rloop/E-0132/jobs12_gs15.jsonl
done_() { grep -q "$1.*\"end\"" $J12 $JL 2>/dev/null; }
claimed() { case $1 in 0) done_ p12acc-P42S16 && done_ p12acc-P42S1a6 && return 1;; 1) done_ p12acc-P42S26 && return 1;; 4) done_ p43prep && done_ p12acc-S43WG && return 1;; 5) done_ p12acc-P43MH6 && return 1;; esac; return 0; }
mem() { nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
G=""
while [ -z "$G" ]; do
  for g in 0 1 4 5; do
    claimed $g && continue
    [ "$(mem $g)" -lt 100 ] || continue; busy $g && continue
    mkdir /tmp/p45gpu_$g 2>/dev/null || continue
    sleep 20; if [ "$(mem $g)" -lt 100 ] && ! busy $g; then G=$g; break; fi; rmdir /tmp/p45gpu_$g
  done
  [ -z "$G" ] && sleep 60
done
s=$(date +%s); echo "{\"run_id\": \"E-0128-p45$A\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
ITEMS=screen8_p35.json bash p12/p12acc.sh $G S45$A > logs/p45screen_S45$A.log 2>&1; rc1=$?
bash code/p39run.sh $G P45${A}6 > logs/p45acc_P45${A}6.log 2>&1; rc=$?
echo "{\"run_id\": \"E-0128-p45$A\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"screen_rc\": $rc1, \"start\": $s}" >> $JL
rmdir /tmp/p45gpu_$G
