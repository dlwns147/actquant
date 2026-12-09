#!/bin/bash
# job.sh <run_id> <gpu_ids|none> <cmd...>
# Detached local job on gs15 (this container), executor rules 4-6: appends the launch line to jobs.jsonl, starts <cmd> with nohup
# (cwd = the tf5 tree, CUDA_VISIBLE_DEVICES=<gpu_ids>, offline HF env), START / EXIT stamps in results/logs/<run_id>.log, the job appends
# its own end line; then the submitted line (pid, host) is appended. Exit code of the job = the workload's own code. (= E-0060 job.sh)
set -eu
E=/SSD/actquant_rloop/work/rloop/experiments/E-0062
RID=$1; GPUS=$2; shift 2; CMD="$*"
LOG=$E/results/logs/$RID.log; mkdir -p $E/results/logs
[ "$GPUS" = none ] && { GPUS=""; NG=0; } || NG=$(echo "$GPUS" | tr ',' '\n' | wc -l)
REV=$(cd $E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-64)
python3 - "$RID" "$GPUS" "$NG" "$LOG" "$CMD" "$REV" >> $E/jobs.jsonl <<'EOF'
import json, sys, datetime, socket
rid, gpus, ng, log, cmd, rev = sys.argv[1:]
print(json.dumps(dict(run_id=rid, exp='E-0062', event='launch', launched=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
                      where=f'local:gpu{gpus}' if gpus else 'local:cpu', host=socket.gethostname().split('.')[0], gpus=int(ng), gpu_ids=gpus,
                      gpu_type='RTX PRO 6000 Blackwell' if gpus else '', log=log, cmd=cmd, code_rev=rev, status='running')))
EOF
export CUDA_VISIBLE_DEVICES=$GPUS PYTHONPATH=/SSD/actquant_rloop/E-0038/pydeps312 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  HF_DATASETS_TRUST_REMOTE_CODE=1 HF_DATASETS_CACHE=/SSD/huggingface/datasets USE_HUB_KERNELS=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
nohup bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; cd /SSD/actquant_rloop/work/search_tf5 && $CMD; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $E/jobs.jsonl; exit \$rc" > $LOG 2>&1 < /dev/null &
PID=$!
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $PID, \"host\": \"$(hostname -s)\"}" >> $E/jobs.jsonl
echo "$RID pid=$PID gpus=$GPUS rev=${REV:0:12}"
