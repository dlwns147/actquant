#!/bin/bash
# E-0126 p2 gs15 chain (login node, nohup): stages run ONE AT A TIME on gs15 GPU 7 (D-102; shared with E-0125). Before each stage: wait until
# GPU 7 has < 1 GiB used and no compute process (poll 120 s); launch with x126.sh run; wait for its end line in the gs15 jobs.jsonl.
# A stage "rid|need|cmd": need = run id that must have ended with status done ("-" = none), else the stage is skipped (skip line).
# After the last stage: x126.sh pull, sum126.py p2 table -> results/p2/summary.md, end line.  Timeout 16 h.
# usage: bash chain126.sh <stages file>   |   bash chain126.sh --test-end <jsonl> <rid>   |   bash chain126.sh --test-gpu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0126; J=$X/jobs.jsonl; GPU=7
SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf -n -o ConnectTimeout=20 gs02-gs15"; GJ=/SSD/actquant_rloop/E-0126/jobs.jsonl
gfree() { local m n; m=$($SSH "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU" 2>/dev/null | tr -d ' ')
  n=$($SSH "nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c \$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)" 2>/dev/null)
  [ -n "$m" ] && [ "$m" -lt 1024 ] && [ "${n:-1}" = 0 ]; }
endst() { grep -h "\"run_id\": \"$2\", \"event\": \"end\"" $1 2>/dev/null | tail -1 | sed -n 's/.*"status": "\([a-z]*\)".*/\1/p'; }
if [ "$1" = --test-end ]; then echo "status=[$(endst $2 $3)]"; exit 0; fi
if [ "$1" = --test-gpu ]; then gfree && echo "GPU $GPU free" || echo "GPU $GPU busy"; exit 0; fi
TMPJ=$X/results/.gj126.jsonl; mkdir -p $X/results
t0=$(date +%s)
while IFS='|' read -r rid need cmd; do
  [ -z "$rid" ] && continue
  if [ "$need" != "-" ] && [ "$(endst $TMPJ $need)" != done ]; then
    echo "{\"run_id\": \"$rid\", \"event\": \"end\", \"status\": \"skipped\", \"note\": \"chain126: $need did not end done\"}" >> $J; continue; fi
  until gfree; do [ $(( $(date +%s) - t0 )) -gt 57600 ] && { echo "{\"run_id\": \"E-0126-p2-chain\", \"event\": \"end\", \"status\": \"timeout\", \"at\": \"$rid\"}" >> $J; exit 1; }; sleep 120; done
  bash $X/code/x126.sh run "$rid" $GPU "$cmd" < /dev/null
  while :; do sleep 120; $SSH "cat $GJ" > $TMPJ 2>/dev/null; st=$(endst $TMPJ $rid); [ -n "$st" ] && break
    [ $(( $(date +%s) - t0 )) -gt 57600 ] && { echo "{\"run_id\": \"E-0126-p2-chain\", \"event\": \"end\", \"status\": \"timeout\", \"at\": \"$rid\"}" >> $J; exit 1; }; done
done < "$1"
bash $X/code/x126.sh pull < /dev/null
mkdir -p $X/results/p2; { echo "## $(date -Is) chain126 ($1)"; python3 $X/code/sum126.py $X/results/gs15/p2; } > $X/results/p2/summary_gs15.md 2>&1
rm -f $TMPJ
echo "{\"run_id\": \"E-0126-p2-chain\", \"event\": \"end\", \"status\": \"done\", \"end\": $(date +%s), \"note\": \"results/gs15 pulled; results/p2/summary_gs15.md\"}" >> $J
