#!/bin/bash
# E-0053 smoke: label-set log-probs, <= 20 items per arm. usage: bash code/smoke.sh <gpu> <run_id> <arm> [<arm> ...]
E=/SSD/actquant_rloop/work/rloop/experiments/E-0053; G=$1; RID=$2; shift 2
LOG=$E/results/logs/$RID.log
CMD="cd /SSD/actquant_rloop/work/search_tf5 && export PYTHONPATH=/SSD/actquant_rloop/E-0038/pydeps312 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1; for arm in $*; do python3 -u $E/code/labelset_smoke.py --arm \$arm --out $E/results/smoke/lp_\${arm/:/_}.jsonl || exit \$?; done"
echo "{\"run_id\": \"$RID\", \"where\": \"local:gpu$G\", \"host\": \"$(hostname -s)\", \"gpus\": 1, \"gpu_ids\": \"$G\", \"gpu_type\": \"RTX PRO 6000 Blackwell\", \"log\": \"$LOG\", \"cmd\": \"$CMD\", \"code_rev\": \"$(cd $E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-12)\", \"status\": \"running\"}" >> $E/jobs.jsonl
CUDA_VISIBLE_DEVICES=$G nohup bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; ( $CMD ); rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $E/jobs.jsonl; exit \$rc" > $LOG 2>&1 &
pid=$!
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $pid, \"host\": \"$(hostname -s)\"}" >> $E/jobs.jsonl
echo launched $RID pid $pid
