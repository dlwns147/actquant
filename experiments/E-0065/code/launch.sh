#!/bin/bash
# E-0065 dev runs: 100 GSM8K train items, 4096 cap, bs 100; 7 arms greedy + kv16 / kv3 / kv2 sampled = 10 detached
# jobs, two per assigned GPU (0, 1, 3, 4, 6). Each job: START / EXIT stamps, its end line in jobs.jsonl.
E=/SSD/actquant_rloop/work/rloop/experiments/E-0065
cd $E
H=$(hostname -s)
REV=$(find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
mkdir -p results/logs results/full/raw
launch() {  # gpu arm decoder
  g=$1; arm=$2; dec=$3; rid=E-0065-dev-${arm}-${dec}; log=results/logs/$rid.log
  cmd="python code/run65.py --arm $arm --decoder $dec --bs 100 --max_new_tokens 4096 --out results/full/raw/${arm}_${dec}.jsonl"
  echo "{\"run_id\": \"$rid\", \"exp\": \"E-0065\", \"event\": \"launch\", \"launched\": \"$(date -Iseconds)\", \"where\": \"local:gpu$g\", \"host\": \"$H\", \"gpus\": 1, \"gpu_ids\": \"$g\", \"gpu_type\": \"RTXPRO6000\", \"log\": \"experiments/E-0065/$log\", \"cmd\": \"$cmd\", \"code_rev\": \"$REV\", \"status\": \"running\"}" >> jobs.jsonl
  CUDA_VISIBLE_DEVICES=$g nohup bash -c "source code/env.sh; s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; $cmd; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$rid\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $E/jobs.jsonl; exit \$rc" > $log 2>&1 &
  echo "{\"run_id\": \"$rid\", \"event\": \"submitted\", \"pid\": $!, \"host\": \"$H\"}" >> jobs.jsonl
}
launch 0 kv16 greedy;   launch 0 kv2_exact greedy
launch 1 kv2 greedy;    launch 1 kv2_taylor greedy
launch 3 kv3 greedy;    launch 3 fp_inject greedy
launch 4 rot2 greedy;   launch 4 kv16 sampled
launch 6 kv2 sampled;   launch 6 kv3 sampled
