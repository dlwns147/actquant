#!/bin/bash
# E-0038 gs15 objective smoke (12-09): one endpoint that has a 12-04 L40S record (dep7, JSD 0.03370386466849595), evaluated twice
# on gs15 / tf5 (repeat-forward determinism), then the lock known-answer check on planted records. Output: results/smoke/obj_tf5/.
set -e -o pipefail
E=/SSD/actquant_rloop/work/rloop/experiments/E-0038; S=$E/results/smoke/obj_tf5
mkdir -p $S; rm -f $S/objective.jsonl
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
python3 -u $E/code/objective_tf5.py --endpoints $E/results/rank_v2/endpoints.json --names dep7 --repeat 2 --out $S/objective.jsonl
python3 -u $E/code/known_answer_lock.py $S/known_answer
