#!/bin/bash
# E-0056 detached job wrapper (rules 4-6): job.sh <run_id> <gpu_ids> <log (relative to project root)> <cmd...>
# Appends the launch line to jobs.jsonl, starts the command detached with START / EXIT stamps and its own end line,
# then appends the submitted line (pid, host). Run from the project root.
set -eu
P=/SSD/actquant_rloop/work/rloop
X=$P/experiments/E-0056
JL=$X/jobs.jsonl
RID=$1; GPUS=$2; LOG=$3; shift 3
CMD="$*"
cd $P
mkdir -p $(dirname $LOG)
NG=$(echo $GPUS | tr , '\n' | wc -l)
REV=$(cd $X && find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
python3 -c "import json,sys,datetime; print(json.dumps(dict(run_id=sys.argv[1], exp='E-0056', event='launch', launched=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), where='local:gpu'+sys.argv[2], host=sys.argv[6], gpus=int(sys.argv[3]), gpu_ids=sys.argv[2], gpu_type='RTXPro6000', stack='tf5', log=sys.argv[4], cmd=sys.argv[5], code_rev=sys.argv[7], status='running')))" \
  $RID $GPUS $NG $LOG "$CMD" "$(hostname -s)" $REV >> $JL
CUDA_VISIBLE_DEVICES=$GPUS PYTHONDONTWRITEBYTECODE=1 nohup bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; $CMD; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $JL; exit \$rc" > $LOG 2>&1 < /dev/null &
PID=$!
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $PID, \"host\": \"$(hostname -s)\", \"gpu_ids\": \"$GPUS\"}" >> $JL
echo "launched $RID pid $PID gpus $GPUS log $LOG"
