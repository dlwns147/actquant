#!/bin/bash
# E-0038 full run: the four missing verdict tasks, one detached A100-80GB sbatch job each (rules 4-6).
set -u
E=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0038
EC=/NAS/SJ/actquant/rloop/experiments/E-0038
REV=fe6efaac0d4cbc0f
declare -A SUP=([json_kv]=de53b2 [kilt_triviaqa]=630ae8 [kilt_hotpotqa]=421134 [icl_clinic150]=d2dca2)
for T in json_kv kilt_triviaqa kilt_hotpotqa icl_clinic150; do
  R=E-0038-verdict-$T
  LOG=$E/results/logs/$R.log
  CMD="bash $E/code/run_verdict.sh $T $EC/results/verdict/$T 221"
  WRAP="s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; $CMD; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$R\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $E/jobs.jsonl; exit \$rc"
  echo "$WRAP" > $E/results/logs/$R.wrap.txt
  python3 -c 'import json,sys; print(json.dumps({"run_id":sys.argv[1],"exp":"E-0038","event":"launch","where":"slurm","gpus":1,"gpu_ids":"","gpu_type":"A100-80GB","log":sys.argv[2],"cmd":sys.argv[3],"code_rev":sys.argv[4],"supersedes":"E-0038-20261204-185129_"+sys.argv[5]+"_cpu_job","status":"running"}))' "$R" "$LOG" "$CMD" "$REV" "${SUP[$T]}" >> $E/jobs.jsonl
  OUT=$(sbatch -p A100-80GB -q add_hpgpu --exclude=n65,n84,n49,n80,n60 --gres=gpu:1 --cpus-per-task=4 --mem=64G -J aqrl_$R -o $LOG --wrap "bash -c '$(printf %s "$WRAP" | sed "s/'/'\\\\''/g")'")
  echo "$OUT"
  JID=$(echo "$OUT" | awk '{print $NF}')
  echo "{\"run_id\": \"$R\", \"event\": \"submitted\", \"job_id\": \"$JID\", \"where\": \"slurm:$JID\"}" >> $E/jobs.jsonl
done
