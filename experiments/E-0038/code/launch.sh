#!/bin/bash
# E-0038 gs15 full run (fix round 3, 12-09): ONE detached job on one local GPU carrying the whole registered path:
#   objective (objective_tf5.py, 12 rank_v2 endpoints: incumbent, dep0-7, matv2_1/5/7) -> lock (lock_tf5.py, gs15 records only)
#   -> verdict stage (run_verdict.sh: reuse the verified 12-04 outputs only for identical picks of that same arch hash; otherwise
#      score every locked pick from lock_tf5/cfgs.json on the 1,326 paired clusters on gs15; rc 3 VERDICT_BLOCKED if HELMET
#      data or the frozen panel is missing) -> finalize.sh (analyze -> per_unit.jsonl ... -> finalize.done -> score.py verdict.json).
# Fix round 4 (12-09 exec_8): objective = complete windows (16 x 16,383 positions, per-block single prefill), ~21.5 s per window,
#   ~70 min for the 12 endpoints; the teacher logits are held in CPU RAM (~80 GB, bf16); GPU peak ~42 GiB. Verdict (distinct or new
#   identical lock): HELMET copy /SSD/actquant_rloop/E-0038/HELMET via code/score2_helmet.py; ~12 task-config runs.
# START/EXIT stamps and its own end line in jobs.jsonl; exits with the first failing stage's code. The submitted line's pid is the job's
# own bash (written by it to <log>.pid; $! would be the setsid fork).
# usage (project root): bash experiments/E-0038/code/launch.sh <gpu id>   (a GPU with no process and < 1 GB used)
set -eu
G=$1; E=/SSD/actquant_rloop/work/rloop/experiments/E-0038; R=E-0038-full-tf5; LOG=$E/results/logs/$R.log
O=$E/results/obj_tf5/objective.jsonl
[ -e $O ] && { echo "$O exists (objective_tf5 appends); move it aside first"; exit 1; }
[ -e $E/results/lock_tf5/lock.json ] && { echo "results/lock_tf5/lock.json exists; move it aside first"; exit 1; }
REV=$(cd $E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
CMD="python3 -u $E/code/objective_tf5.py --endpoints $E/results/rank_v2/endpoints.json --out $O && python3 -u $E/code/lock_tf5.py --obj $O --out $E/results/lock_tf5 && bash $E/code/run_verdict.sh $E/results/lock_tf5 $E/results/verdict_tf5 && bash $E/code/finalize.sh"
python3 -c 'import json,sys; print(json.dumps({"run_id":sys.argv[1],"exp":"E-0038","event":"launch","where":"local:gpu"+sys.argv[5],"host":sys.argv[6],"gpus":1,"gpu_ids":sys.argv[5],"gpu_type":"RTX PRO 6000 Blackwell","log":sys.argv[2],"cmd":sys.argv[3],"code_rev":sys.argv[4],"status":"running"}))' "$R" "$LOG" "$CMD" "$REV" "$G" "$(hostname -s)" >> $E/jobs.jsonl
rm -f $LOG.pid
CUDA_VISIBLE_DEVICES=$G nohup setsid bash -c "echo \$\$ > $LOG.pid; s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; $CMD; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$R\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $E/jobs.jsonl; exit \$rc" > $LOG 2>&1 < /dev/null &
for i in 1 2 3 4 5 6 7 8 9 10; do [ -s $LOG.pid ] && break; sleep 1; done; P=$(cat $LOG.pid)   # the job bash itself ($! is the setsid fork)
echo "{\"run_id\": \"$R\", \"event\": \"submitted\", \"pid\": $P, \"host\": \"$(hostname -s)\", \"where\": \"local:gpu$G\"}" >> $E/jobs.jsonl
echo "launched $R pid $P gpu $G log $LOG"
