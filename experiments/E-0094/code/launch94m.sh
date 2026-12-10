#!/bin/bash
# exec_6 launch: 5 detached lanes. Arm 6 (progressive KV, T24a / T24c) is NOT in the plan: slot "T24a_prog" is reserved on the GPU 3 lane (add it to its list after E-0093 step 15).
E94=/SSD/actquant_rloop/work/rloop/experiments/E-0094; H=$(hostname -s); cd $E94
lane() { G=$1; shift; RID=E-0094-x6m$G
  echo "{\"run_id\": \"$RID\", \"exp\": \"E-0094\", \"event\": \"launch\", \"where\": \"local:gpu$G\", \"host\": \"$H\", \"gpus\": 1, \"gpu_ids\": \"$G\", \"gpu_type\": \"RTXPro6000\", \"log\": \"experiments/E-0094/results/logs/$RID.log\", \"cmd\": \"bash code/lane94m.sh $G $*\", \"status\": \"running\"}" >> jobs.jsonl
  nohup bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=$G\"; bash code/lane94m.sh $G $*; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $E94/jobs.jsonl; exit \$rc" > results/logs/$RID.log 2>&1 &
  echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $!, \"host\": \"$H\"}" >> jobs.jsonl; }
lane 1 T24a_knap T24a_knap_long T1_knap_long
lane 2 T24a_grid T24a_knap_short T1_knap_short
lane 3 T24a_uniform T1_knap
lane 4 T1_uniform T1_grid
lane 0 fp16
