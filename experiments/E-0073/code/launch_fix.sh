#!/bin/bash
# exec_2 fix round: E-0073-arms-g4b supersedes E-0073-arms-g4 (OOM at bucket 4 fp: Force kept a view of every step's
# full log-softmax). Runs with tf73b.py (leak fix, bit-identical numerics; allocator capped at 88 GiB) on GPU 4:
#  step 1: the remaining item-2 buckets 4,5 of arms-g4's options (fp + gga+pw-rtn, gga+pw-weyl, pace48, rtn8) -> tf_arms_g4
#  step 2: after E-0073-comp-arms-g5 has ended (its tf_arms_g5 phase runs the old tf73.py and hits the same OOM at
#          bucket 4), buckets 4,5 of its arms (fp + gga-rtn, gga-weyl, ef8) -> tf_arms_g5 (existing files skipped)
#  then finalize.sh as registered. GPU-h bound: timeouts 2.0 h + 1.6 h.
E=/SSD/actquant_rloop/work/rloop/experiments/E-0073
RID=E-0073-arms-g4b; GPU=4; LOG=$E/results/logs/$RID.log
CMD='E73_MEM_GIB=88 timeout 2.0h python3 -u $E73/code/tf73b.py --buckets 4,5 --opts gga+pw-rtn,gga+pw-weyl,pace48,rtn8 --out $E73/results/tf_arms_g4; r1=$?; w=0; while ! grep -q "^EXIT" $E73/results/logs/E-0073-comp-arms-g5.log && [ $w -lt 180 ]; do sleep 60; w=$((w+1)); done; E73_MEM_GIB=88 timeout 1.6h python3 -u $E73/code/tf73b.py --buckets 4,5 --opts gga-rtn,gga-weyl,ef8 --out $E73/results/tf_arms_g5; r2=$?; bash $E73/code/finalize.sh; exit $((r1 > r2 ? r1 : r2))'
REV=$(git -C /SSD/actquant_rloop/work/rloop rev-parse --short HEAD)
CH=$(cd $E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
python3 - "$RID" "$GPU" "$LOG" "$CMD" "$REV" "$CH" "$(hostname -s)" <<'PY' >> $E/jobs.jsonl
import json, sys
r, g, l, c, rev, ch, h = sys.argv[1:]
print(json.dumps({"run_id": r, "where": f"local:gpu{g}", "gpus": 1, "gpu_ids": g, "gpu_type": "RTX PRO 6000 Blackwell",
                  "log": l, "cmd": c, "code_rev": f"{rev} code_sha {ch}", "status": "running",
                  "supersedes": "E-0073-arms-g4", "host": h}))
PY
PID=$(bash $E/code/job.sh "$RID" "$GPU" "$LOG" "$CMD")
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $PID, \"host\": \"$(hostname -s)\"}" >> $E/jobs.jsonl
echo "$RID pid $PID log $LOG"
