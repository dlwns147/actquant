#!/bin/bash
# job.sh <run_id> <command...>: launch line, detached job with START / EXIT stamps and end line, submitted line. GPU 3.
source /SSD/actquant_rloop/work/rloop/experiments/E-0082/code/env.sh
cd $E82; RID=$1; shift; CMD="$*"; J=$E82/jobs.jsonl; LOG=$E82/results/logs/$RID.log
REV=$(find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
python - "$RID" "$CMD" "$REV" >> $J <<'PY'
import json, sys, datetime, socket
r, c, v = sys.argv[1:]
print(json.dumps(dict(run_id=r, exp="E-0082", event="launch", launched=datetime.datetime.now().isoformat(timespec="seconds"),
  where="local:gpu3", host=socket.gethostname().split(".")[0], gpus=1, gpu_ids="3", gpu_type="RTX PRO 6000 Blackwell",
  log=f"experiments/E-0082/results/logs/{r}.log", cmd=c, code_rev=v, status="running")))
PY
nohup bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; $CMD; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $J; exit \$rc" > $LOG 2>&1 < /dev/null &
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $!, \"host\": \"$(hostname -s)\"}" >> $J
echo "launched $RID pid $!"
