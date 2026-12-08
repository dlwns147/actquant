#!/bin/bash
# E-0054 full run: exactly the registered arms, each a detached job on gs15 GPU 3 (4B) or 4 (2B), with jobs.jsonl lines.
#  GSM8K 200 problems x {fp, kv4, s8, s8ef} x {4b, 2b}; NIAH 16K 50 prompts x {fp, kv2} then PACE 32K PPL {none, pace48}
#  per model; trace NLL 50 E-0049 items x {fp, gga4, stepquant4} on 4B (2 shards).
cd /SSD/actquant_rloop/work/rloop
source experiments/E-0054/code/env.sh
E=$E54; H=$(hostname -s)
REV=$(cd $E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
mkdir -p $E/results/gsm8k $E/results/niah $E/results/pace $E/results/trace $E/results/logs
launch() {  # run_id gpu cmd
  local RID=$1 G=$2 CMD=$3 LOG=$E/results/logs/$1.log
  echo "{\"run_id\": \"$RID\", \"exp\": \"E-0054\", \"event\": \"launch\", \"launched\": \"$(date -Is)\", \"where\": \"local:gpu$G\", \"host\": \"$H\", \"gpus\": 1, \"gpu_ids\": \"$G\", \"gpu_type\": \"RTXPRO6000\", \"log\": \"experiments/E-0054/results/logs/$RID.log\", \"cmd\": $(python -c 'import json,sys;print(json.dumps(sys.argv[1]))' "$CMD"), \"code_rev\": \"$REV\", \"status\": \"running\"}" >> $E/jobs.jsonl
  CUDA_VISIBLE_DEVICES=$G nohup bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; $CMD; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $E/jobs.jsonl; exit \$rc" > $LOG 2>&1 &
  echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $!, \"host\": \"$H\"}" >> $E/jobs.jsonl
  echo "launched $RID pid $!"
}
for M in 4b 2b; do
  [ $M = 4b ] && G=3 MP=$M4B || G=4 MP=$M2B
  for A in fp kv4 s8 s8ef; do
    launch E-0054-gsm8k-$M-$A $G "python $HQ/scripts/run_gsm8k.py --config $E/code/configs/gsm8k_${M}_${A}.yaml"
  done
  launch E-0054-niah-pace-$M $G "python $HQ/scripts/run_niah.py --config $E/code/configs/niah_${M}.yaml && python $E/code/pace_ppl.py --model $MP --out $E/results/pace/$M.jsonl"
done
for K in 0 1; do
  launch E-0054-trace-4b-s$K 3 "python $E/code/trace_nll.py --model $M4B --n_items 50 --shard $K --n_shards 2 --out $E/results/trace/4b_s$K.jsonl"
done
