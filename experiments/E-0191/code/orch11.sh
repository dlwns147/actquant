#!/bin/bash
# orch11.sh: step 11 job bookkeeping. Launches seed 1 of LW, LH, LD while < 8 aqrl_ jobs are in the pool; when a chain job (lin1, fLE, fLG) has written an arm and the single-arm job of its NEXT arm already runs, the chain is cancelled; if that job still waits, the single-arm job is cancelled and the chain goes on. Touches only these named jobs of mine
cd /login2-data/leesangjun/SJ/actquant/rloop; F=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f; R=/SSD/actquant_rloop/work/rloop/experiments/E-0191/code/run191u.sh; L=experiments/E-0191/log.md
q() { squeue -u "$USER" -h -n "aqrl_E-0191-slurm-$1" -o "%i %T"; }
ok() { [ -s $F/f$1.jsonl.info.json ] && [ "$(wc -l < $F/f$1.jsonl)" = 200 ]; }
nx() { # chain, arm written, next arm
  grep -qx "$1 $2" <<< "$DONE" && return; ok $2 || return; local c s; c=$(q $1); [ -z "$c" ] && return; DONE+=$'\n'"$1 $2"; s=$(q s$3)
  if [[ $s == *RUNNING* ]] || ok $3; then scancel ${c%% *}; echo "$(date '+%F %H:%M') (clock) chain job $1 cancelled by orch11 after f$2: f$3 runs in its own job." >> $L
  elif [ -n "$s" ]; then scancel ${s%% *}; echo "$(date '+%F %H:%M') (clock) single job s$3 cancelled by orch11 (still waiting): chain $1 runs it." >> $L; fi; }
DONE=; todo=(LW_1:W5S LH_1:HX1017 LD_1:DB7)
for i in $(seq 700); do
  while [ ${#todo[@]} -gt 0 ] && [ "$(squeue -u "$USER" -h -p RTXPro6000 -o %j | grep -c '^aqrl_')" -lt 8 ]; do x=${todo[0]}; todo=("${todo[@]:1}"); n=${x%%:*}; python3 scripts/lab.py run E-0191 --gpus 1 --hours 0.8 --note "step 11 arm f$n as its own job" -- env PART=RTXPro6000 bash experiments/E-0191/code/sjobcmd191.sh s$n "bash $R f$x:HX1017" 2>&1 | tail -1; sleep 15; done
  nx lin1 LW_0 LH_0; nx lin1 LH_0 LD_0; nx lin1 LD_0 LW_1; nx lin1 LW_1 LH_1; nx lin1 LH_1 LD_1; nx fLE LE_0 LE_1; nx fLG LG_0 LG_1
  a=1; for y in LW LH LD LE LG; do ok ${y}_0 && ok ${y}_1 || a=0; done; [ $a = 1 ] && { echo all arms written; exit 0; }; sleep 20; done
