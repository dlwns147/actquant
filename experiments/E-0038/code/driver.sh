#!/bin/bash
# E-0038 full run: every step through the rloop job command (measured compute). Runs detached; log in results/logs/driver.log.
#   nohup setsid bash experiments/E-0038/code/driver.sh > /dev/null 2>&1 &
cd /login2-data/leesangjun/SJ/actquant/rloop
R=experiments/E-0038/results; mkdir -p $R/logs; LOG=$R/logs/driver.log
J="/usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0038"
CPU="--gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G"
A100="--gpus 1 --slurm=--partition=A100-80GB --slurm=--qos=add_hpgpu --slurm=--exclude=n65,n84,n49,n80,n60"
PIP="pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl"
S="python3 -u tests/rloop/t13_dependency_poc.py --cap 5.762 --seed 118"
CJ=/login2-data/leesangjun/sbatch/actquant/cpu_job.sh
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
NSH=8; TASKS="json_kv kilt_nq kilt_triviaqa kilt_hotpotqa icl_banking77 icl_clinic150"

log "step 1: menu + panels"
[ -f $R/menu/menu.json ] || $J $CPU -- bash $CJ "$PIP && $S --phase menu" >> $LOG 2>&1 &
for t in $TASKS; do [ -f $R/panel/part_$t.json ] || $J $CPU -- bash $CJ "$PIP && $S --phase panel --task $t" >> $LOG 2>&1 & done
wait
[ -f $R/menu/menu.json ] || { log "FAIL menu"; exit 1; }
for t in $TASKS; do [ -f $R/panel/part_$t.json ] || { log "FAIL panel $t"; exit 1; }; done
$J $CPU -- bash $CJ "$S --phase lockpanel" >> $LOG 2>&1 || { log "FAIL lockpanel"; exit 1; }

log "step 2: trace $NSH shards"
NE=$(python3 -c "import json;print(json.load(open('$R/menu/menu.json'))['n_edges'])")
for k in $(seq 0 $((NSH-1))); do
  f=$R/trace/shard_$(printf %02d $k)_of_$(printf %02d $NSH).jsonl
  $J -- bash $CJ "$PIP && $S --phase trace --shard $k --nshard $NSH" >> $LOG 2>&1 &
done
wait
NT=$(cat $R/trace/shard_*.jsonl 2>/dev/null | wc -l); log "traced $NT / $NE"
[ "$NT" -ge "$NE" ] || { log "FAIL trace incomplete"; exit 1; }

log "step 3: rank + objective + lock"
$J -- bash $CJ "$PIP && $S --phase rank && $S --phase objective && $S --phase lock" >> $LOG 2>&1
[ -f $R/lock/cfgs.json ] || { log "FAIL rank/objective/lock"; exit 1; }

log "step 4: verdict (A100, one job per task and configuration)"
NC=$(python3 -c "import json;print(len(json.load(open('$R/lock/cfgs.json'))))")
for c in $(seq 0 $((NC-1))); do
  python3 -c "import json;c=json.load(open('$R/lock/cfgs.json'));json.dump([c[$c]],open('$R/lock/cfg_$c.json','w'))"
  for t in $TASKS; do
    $J $A100 -- bash $CJ "$PIP && python3 -u tests/rloop/e0013_score2.py --cfgs /NAS/SJ/actquant/rloop/$R/lock/cfg_$c.json --panel /NAS/SJ/actquant/rloop/$R/panel/panel_items.jsonl --m 221 --tasks $t --out /NAS/SJ/actquant/rloop/$R/verdict/$t" >> $LOG 2>&1 &
  done
done
wait

log "step 5: analyze"
$J $CPU -- bash $CJ "$S --phase analyze" >> $LOG 2>&1 || { log "FAIL analyze"; exit 1; }
log "DONE"
