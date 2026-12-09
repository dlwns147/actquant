#!/bin/bash
# Launches the single registered pipeline job E-0075-pipe on GPU 2 (detached, jobs.jsonl lines per rules 4-6).
E=/SSD/actquant_rloop/work/rloop/experiments/E-0075
RID=E-0075-pipe; LOG=$E/results/logs/$RID.log; GPU=${GPU:-2}
REV=$(cd $E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
echo "{\"run_id\": \"$RID\", \"exp\": \"E-0075\", \"event\": \"launch\", \"launched\": \"$(date -Is)\", \"where\": \"local:gpu$GPU\", \"host\": \"$(hostname -s)\", \"gpus\": 1, \"gpu_ids\": \"$GPU\", \"gpu_type\": \"RTXPRO6000\", \"log\": \"experiments/E-0075/results/logs/$RID.log\", \"cmd\": \"bash code/pipeline.sh\", \"code_rev\": \"$REV\", \"status\": \"running\"}" >> $E/jobs.jsonl
CUDA_VISIBLE_DEVICES=$GPU nohup bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; bash $E/code/pipeline.sh; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $E/jobs.jsonl; exit \$rc" > $LOG 2>&1 &
PID=$!
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $PID, \"host\": \"$(hostname -s)\"}" >> $E/jobs.jsonl
echo launched $RID pid $PID
