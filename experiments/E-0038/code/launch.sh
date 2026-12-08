#!/bin/bash
# E-0038 gs15 full run (tf5 port, 12-09): the registered objective on all 12 rank_v2 endpoints (incumbent, dep0-7, matv2_1/5/7)
# on ONE local GPU, then the lock (lock_tf5.py: gs15 records only). One detached job with START/EXIT stamps and its own end line.
# usage (project root): bash experiments/E-0038/code/launch.sh <gpu id>   (a GPU with no process and < 1 GB used)
set -eu
G=$1; E=/SSD/actquant_rloop/work/rloop/experiments/E-0038; R=E-0038-obj-tf5; LOG=$E/results/logs/$R.log
O=$E/results/obj_tf5/objective.jsonl
[ -e $O ] && { echo "$O exists (objective_tf5 appends); move it aside first"; exit 1; }
REV=$(cd $E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
CMD="python3 -u $E/code/objective_tf5.py --endpoints $E/results/rank_v2/endpoints.json --out $O && python3 -u $E/code/lock_tf5.py --obj $O --out $E/results/lock_tf5"
python3 -c 'import json,sys; print(json.dumps({"run_id":sys.argv[1],"exp":"E-0038","event":"launch","where":"local:gpu"+sys.argv[5],"host":"5db169831d83","gpus":1,"gpu_ids":sys.argv[5],"gpu_type":"RTX PRO 6000 Blackwell","log":sys.argv[2],"cmd":sys.argv[3],"code_rev":sys.argv[4],"status":"running"}))' "$R" "$LOG" "$CMD" "$REV" "$G" >> $E/jobs.jsonl
CUDA_VISIBLE_DEVICES=$G nohup setsid bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; $CMD; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$R\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $E/jobs.jsonl; exit \$rc" > $LOG 2>&1 < /dev/null &
P=$!
echo "{\"run_id\": \"$R\", \"event\": \"submitted\", \"pid\": $P, \"host\": \"$(hostname -s)\", \"where\": \"local:gpu$G\"}" >> $E/jobs.jsonl
echo "launched $R pid $P gpu $G log $LOG"
