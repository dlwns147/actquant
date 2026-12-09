#!/bin/bash
# E-0055: launch ONE detached scoring process (one arm) with its jobs.jsonl lines (PROCESS rules 4-6).
# (env WAIT_PID=<pid>: the logged command first waits until that process ends)
# usage: bash code/job.sh <gpu> <run_id> <arm> <out.jsonl> [extra score_items.py args...]
E=/SSD/actquant_rloop/work/rloop/experiments/E-0055; G=$1; RID=$2; ARM=$3; OUT=$4; shift 4
LOG=$E/results/logs/$RID.log; mkdir -p $E/results/logs "$(dirname $OUT)"
PRE=""; [ -n "$WAIT_PID" ] && PRE="while kill -0 $WAIT_PID 2>/dev/null; do sleep 60; done; "
CMD="${PRE}cd /SSD/actquant_rloop/work/search_tf5 && export PYTHONPATH=/SSD/actquant_rloop/E-0038/pydeps312 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1; python3 -u $E/code/score_items.py --arm $ARM --out $OUT $*"
REV=$(cd $E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-12)
python3 -c "import json,sys; print(json.dumps(dict(run_id=sys.argv[1], where='local:gpu'+sys.argv[2], host=sys.argv[3], gpus=1, gpu_ids=sys.argv[2], gpu_type='RTX PRO 6000 Blackwell', log=sys.argv[4], cmd=sys.argv[5], code_rev=sys.argv[6], status='running')))" \
  "$RID" "$G" "$(hostname -s)" "$LOG" "$CMD" "$REV" >> $E/jobs.jsonl
CUDA_VISIBLE_DEVICES=$G nohup bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; ( $CMD ); rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $E/jobs.jsonl; exit \$rc" > $LOG 2>&1 &
pid=$!
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $pid, \"host\": \"$(hostname -s)\"}" >> $E/jobs.jsonl
echo "launched $RID pid $pid gpu $G"
