#!/bin/bash
# E-0038 fix round 2: launch one detached Slurm job (rules 4-6). usage: launch.sh <run_id> <cpu|l40s|a100> <gpus> <host command>
# The host command runs inside `bash -c` with START/EXIT stamps and appends its own end line to jobs.jsonl.
set -u
R=$1; KIND=$2; NG=$3; CMD=$4
E=/home1/leesangjun/SJ/actquant/rloop/experiments/E-0038
LOG=$E/results/logs/$R.log
REV=$(cd $E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
case $KIND in
  cpu)  SB="-p cpu-max16,cpu-max10,cpu-max24 -q nogpu -c 4 --mem=32G"; GT=none ;;
  l40s) SB="-p L40S -q normal ${EXCL:-} --gres=gpu:1 --cpus-per-task=4 --mem=64G"; GT=L40S ;;
  a100) SB="-p A100-80GB -q add_hpgpu --exclude=n65,n84,n49,n80,n60 --gres=gpu:1 --cpus-per-task=4 --mem=64G"; GT=A100-80GB ;;
esac
WRAP="s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; $CMD; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$R\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $E/jobs.jsonl; exit \$rc"
echo "$WRAP" > $E/results/logs/$R.wrap.txt
python3 -c 'import json,sys; print(json.dumps({"run_id":sys.argv[1],"exp":"E-0038","event":"launch","where":"slurm","gpus":int(sys.argv[5]),"gpu_ids":"","gpu_type":sys.argv[6],"log":sys.argv[2],"cmd":sys.argv[3],"code_rev":sys.argv[4],"status":"running"}))' "$R" "$LOG" "$CMD" "$REV" "$NG" "$GT" >> $E/jobs.jsonl
OUT=$(sbatch $SB -J aqrl_$R -o $LOG --wrap "bash -c '$(printf %s "$WRAP" | sed "s/'/'\\\\''/g")'")
echo "$OUT"
JID=$(echo "$OUT" | awk '{print $NF}')
echo "{\"run_id\": \"$R\", \"event\": \"submitted\", \"job_id\": \"$JID\", \"where\": \"slurm:$JID\"}" >> $E/jobs.jsonl
squeue -h -j $JID -o %T,%r
