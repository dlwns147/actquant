#!/bin/bash
# E-0106 gs15 job (inside aqrl_main): bash job106g.sh <run_id> <gpu> "<cmd>" -> prints "<run_id> <pid>"; refuses a GPU with >= 1 GiB used.
RID=$1; G=$2; CMD=$3; E=/SSD/actquant_rloop/work/rloop/experiments; L=$E/E-0106/results/logs/$RID.log; mkdir -p $E/E-0106/results/logs
u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 1024 ] || { echo "busy $G $u"; exit 1; }
nohup bash -c "source /SSD/actquant_rloop/work/e98j_code/code/env_x14.sh >/dev/null 2>&1; export PYTHONPATH=$E/E-0106/code:$E/E-0099/code:\$PYTHONPATH CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd \$TF5; s=\$(date +%s); echo START \$s \$(hostname) GPUS=$G; $CMD; rc=\$?; echo EXIT \$rc \$(date +%s); echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"end\\\": \$(date +%s)}\" >> $E/E-0106/jobs_gs15.jsonl" > $L 2>&1 < /dev/null &
echo "$RID $!"
