#!/bin/bash
# exec_10 lane on GPU 2: lane94dep.sh <run_id> <log> <dep94.py args...>   (jobs.jsonl start line is appended by the caller; end line here)
RID=$1; LOG=$2; shift 2
E94=/SSD/actquant_rloop/work/rloop/experiments/E-0094; E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093
export CUDA_VISIBLE_DEVICES=2; source $E93/code/env.sh; export PYTHONPATH=$E94/code:$PYTHONPATH; cd $TF5
s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"
python -u $E94/code/dep94.py "$@"; rc=$?
e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"$RID\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> $E94/jobs.jsonl
exit $rc
