#!/bin/bash
# E-0066 detached (copy of E-0064 job.sh) job wrapper (rules 4-6): job.sh <run_id> <gpu> <command...>
# Appends the launch line, starts the command detached with START/EXIT stamps and its end line, appends the pid line.
cd /SSD/actquant_rloop/work/rloop
source experiments/E-0066/code/env.sh
RID=$1; G=$2; shift 2; CMD="$*"
E=$E66; H=$(hostname -s); LOG=$E/results/logs/$RID.log; mkdir -p $E/results/logs
REV=$(cd $E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
python -c 'import json,sys,datetime; print(json.dumps({"run_id": sys.argv[1], "exp": "E-0066", "event": "launch", "launched": datetime.datetime.now().isoformat(timespec="seconds"), "where": "local:gpu" + sys.argv[2], "host": sys.argv[3], "gpus": 1, "gpu_ids": sys.argv[2], "gpu_type": "RTXPRO6000", "log": "experiments/E-0066/results/logs/" + sys.argv[1] + ".log", "cmd": sys.argv[4], "code_rev": sys.argv[5], "status": "running"}))' "$RID" "$G" "$H" "$CMD" "$REV" >> $E/jobs.jsonl
CUDA_VISIBLE_DEVICES=$G nohup bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; $CMD; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $E/jobs.jsonl; exit \$rc" > $LOG 2>&1 &
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $!, \"host\": \"$H\"}" >> $E/jobs.jsonl
echo "launched $RID pid $!"
