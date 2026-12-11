#!/bin/bash
# launch.sh <run_id> <gpu_ids> "<cmd>" — push, record the launch line in jobs.jsonl (before), start on gs15, record "submitted".
set -u -o pipefail
P=/login2-data/leesangjun/SJ/actquant/rloop; E=E-0047; J=$P/experiments/$E/jobs.jsonl
RID=$1; G=$2; CMD=$3
cd $P || exit 1
bash tools/gs15/push.sh $E > /dev/null || { echo "push failed"; exit 1; }
REV=$(cd experiments/$E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)+hyb$(cat /login2-data/leesangjun/SJ/actquant/search_tf5/model/hybrid/*.py | sha256sum | cut -c1-8)
N=$(echo "$G" | tr ',' '\n' | wc -l)
python3 -c 'import json,sys; print(json.dumps(dict(run_id=sys.argv[1], exp="E-0047", event="launch", launched=sys.argv[2], where="ssh:gs15:gpu"+sys.argv[3], gpus=int(sys.argv[4]), gpu_ids=sys.argv[3], gpu_type="RTXPro6000", stack="tf5", attn="sdpa", log="experiments/E-0047/results/logs/%s.log" % sys.argv[1], cmd=sys.argv[5], code_rev=sys.argv[6], status="running")))' \
  "$RID" "$(date -Is)" "$G" "$N" "$CMD" "$REV" >> $J
if bash tools/gs15/run.sh $E $RID $G tf5 "$CMD" > /dev/null; then
  echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"container\": \"aqrl_${E}_$RID\"}" >> $J; echo "started $RID gpu $G rev $REV"
else
  echo "{\"run_id\": \"$RID\", \"status\": \"failed\", \"rc\": -1, \"note\": \"launch refused\"}" >> $J; echo "launch failed $RID"; exit 1
fi
