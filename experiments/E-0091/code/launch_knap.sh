#!/bin/bash
# PREPARED, NOT LAUNCHED. Dense knap5.155 / grid5.155 (engine93x) after E-0093 step 6: refuses until code/guard_s6.py prints PASS (needs results/s6/PASS).
# Their picks use ThinK pruning and groups 32 / 64: run91d.py uses engine93x 'fake' mode for them (see report: PI to confirm). Units run from plan6.json's n.
#   bash code/launch_knap.sh <gpu> [<gpu> ...]       (each lane takes the arms in turn: first claims knap5.155, then grid5.155)
cd /SSD/actquant_rloop/work/rloop/experiments/E-0091 || exit 1
python3 code/guard_s6.py || { echo "guard not passed; nothing started"; exit 1; }
[ -f results/plan6.json ] || { echo "no plan6.json (uniform arms' timing not done)"; exit 1; }
for G in "$@"; do used=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 1000 ] || { echo "GPU $G in use; nothing started"; exit 1; }; done
for G in "$@"; do bash code/job.sh E-0091-r6-k$G $G dense6 "bash \$E91/code/lane6k.sh"; done
