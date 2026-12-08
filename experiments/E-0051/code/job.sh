#!/bin/bash
# job.sh <run_id> <gpu_ids> <log (relative to the experiment)> <cmd...>
# Launches <cmd> as a detached local process on gs15 (this container) with CUDA_VISIBLE_DEVICES=<gpu_ids>,
# cwd = the experiment folder, START / EXIT stamps in <log>; appends the launch line, the submitted line (pid) and,
# from the job itself, its end line to jobs.jsonl (executor rules 4-6).
set -eu
E=/SSD/actquant_rloop/work/rloop/experiments/E-0051
RID=$1; GPUS=$2; LOG=$3; shift 3; CMD="$*"
cd $E
REV=$(find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
NG=$(echo "$GPUS" | tr ',' '\n' | wc -l)
python3 - "$RID" "$GPUS" "$NG" "$LOG" "$CMD" "$REV" >> $E/jobs.jsonl <<'EOF'
import json, sys, datetime
rid, gpus, ng, log, cmd, rev = sys.argv[1:]
print(json.dumps(dict(run_id=rid, exp='E-0051', event='launch', launched=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
                      where=f'local:gpu{gpus}', host=__import__('socket').gethostname(), gpus=int(ng), gpu_ids=gpus, gpu_type='RTXPRO6000',
                      log=f'experiments/E-0051/{log}', cmd=cmd, code_rev=rev, status='running')))
EOF
export CUDA_VISIBLE_DEVICES=$GPUS E51_SEARCH=/SSD/actquant_rloop/E-0051/nas/actquant/search_tf5 \
  E51_PACKED3_BUILD=/SSD/actquant_rloop/E-0051/build KIVI_PACKED_BUILD=/SSD/actquant_rloop/E-0051/build \
  HF_HOME=/SSD/actquant_rloop/E-0051/hf TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
nohup bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; cd $E; $CMD; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $E/jobs.jsonl; exit \$rc" > $E/$LOG 2>&1 < /dev/null &
PID=$!
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $PID, \"host\": \"$(hostname -s)\"}" >> $E/jobs.jsonl
echo "$RID pid=$PID gpus=$GPUS rev=$REV"
