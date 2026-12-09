#!/bin/bash
# E-0056 launch (gs15 container, local GPUs 2 and 5 as assigned; no Slurm). Exactly the registered scope: two detached
# jobs, one per budget: E-0056-full-b5155 (allocations 0-4) on GPU 2, E-0056-full-b5762 (allocations 5-9) on GPU 5;
# 100 prompts per allocation, every eligible event in all 7 arms. Refuses when finalize.done exists, when the code tree
# is not the smoke-gated tree, or when an assigned GPU has a process / >= 1 GB used. Run from the project root:
#   bash experiments/E-0056/code/launch.sh        then, after both jobs end:  bash experiments/E-0056/code/finalize.sh
set -eu
P=/SSD/actquant_rloop/work/rloop
X=$P/experiments/E-0056
cd $P
[ -e $X/results/finalize.done ] && { echo "finalize.done exists: refusing" >&2; exit 2; }
REV=$(cd $X && find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
GATE=$(python3 -c "import json; g=json.load(open('$X/results/smoke/gate.json')); print(g['code_hash'] if g['passed'] else 'FAIL')")
[ "$GATE" = "$REV" ] || { echo "code tree $REV is not the smoke-gated tree ($GATE): refusing" >&2; exit 4; }
busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
for g in 2 5; do
  line=$(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | awk -F', *' -v g=$g '$1==g')
  uuid=$(echo "$line" | awk -F', *' '{print $2}'); mem=$(echo "$line" | awk -F', *' '{print $3}')
  { echo "$busy" | grep -q "$uuid" || [ "$mem" -ge 1024 ]; } && { echo "GPU $g busy ($mem MiB): refusing" >&2; exit 3; }
done
bash $X/code/job.sh E-0056-full-b5155 2 experiments/E-0056/results/logs/E-0056-full-b5155.log bash $X/code/run_budget.sh 5.155
bash $X/code/job.sh E-0056-full-b5762 5 experiments/E-0056/results/logs/E-0056-full-b5762.log bash $X/code/run_budget.sh 5.762
