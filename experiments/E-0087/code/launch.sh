#!/bin/bash
# launch.sh <hybrid|dense> <gpu>. One detached job per model. hybrid: 3 benchmarks x 2 arms, <= 1.5 h each (9 h); dense: 2 arms, <= 2.3 h each (4.6 h).
# Resumable: hybrid skips finished benchmark x arm batches, dense skips finished items. Refuses to start twice.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0087; K=$1; G=${2:?gpu}
grep -q "\"run_id\": \"E-0087-full-$K\"" jobs.jsonl 2>/dev/null && { echo "E-0087-full-$K already launched"; exit 1; }
used=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 1000 ] || { echo "GPU $G in use ($used MiB)"; exit 1; }
case $K in
hybrid) bash code/job.sh E-0087-full-hybrid $G hybrid 'rc=0; for b in math gpqa aime; do for x in fp kv2; do timeout 5400 python $E87/code/hybrid87.py --arm $x --benches $b --out $RAW || rc=1; done; done; (exit $rc)';;
dense) bash code/job.sh E-0087-full-dense $G dense 'rc=0; for x in fp16 w4kv2; do timeout 8280 python $E87/code/dense87.py --arm $x --out $RAW || rc=1; done; (exit $rc)';;
esac
