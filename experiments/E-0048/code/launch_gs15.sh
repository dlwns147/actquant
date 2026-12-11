#!/bin/bash
# launch_gs15.sh <run_id> <gpu_ids> "<python args after python3 -u /NAS/.../code/>" — jobs.jsonl launch line, run.sh, submitted line
set -u
cd /login2-data/leesangjun/SJ/actquant/rloop
RID=$1; G=$2; ARGS=$3
J=experiments/E-0048/jobs.jsonl
REV=$(cd experiments/E-0048 && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
CMD="python3 -u /NAS/SJ/actquant/rloop/experiments/E-0048/code/$ARGS"
N=$(echo "$G" | tr ',' '\n' | wc -l)
python3 -c 'import json,sys,datetime; print(json.dumps({"run_id": sys.argv[1], "exp": "E-0048", "event": "launch", "launched": datetime.datetime.now().isoformat(timespec="seconds"), "where": "ssh:gs15:gpu"+sys.argv[2], "gpus": int(sys.argv[5]), "gpu_ids": sys.argv[2], "gpu_type": "RTXPro6000", "stack": "tf5", "attn": "sdpa (4.51.3 sdpa registered by model.tf5; decode packed arms: kernels)", "log": "experiments/E-0048/results/logs/"+sys.argv[1]+".log", "cmd": sys.argv[3], "code_rev": sys.argv[4], "status": "running"}))' "$RID" "$G" "$CMD" "$REV" "$N" >> $J
out=$(bash tools/gs15/run.sh E-0048 "$RID" "$G" tf5 "$CMD" 2>&1); echo "$out" | head -2
if echo "$out" | grep -q '^started'; then
  echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"container\": \"aqrl_E-0048_$RID\", \"pid\": null}" >> $J
else
  echo "{\"run_id\": \"$RID\", \"event\": \"end\", \"status\": \"failed\", \"rc\": -1, \"note\": \"launch refused: $(echo $out | tr -d '"' | cut -c1-200)\"}" >> $J
fi
