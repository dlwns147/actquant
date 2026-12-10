#!/bin/bash
# E-0093 step 8 follow-up lane: after E-0093-s8lane2 has ended, on an EMPTY GPU (two checks 300 s apart, never another E-0093 lane's GPU):
# packed vs rotated fake with the SAME fake W4 ($QW), arms kv2p / kv4, greedy 1,024, B = 1 only (invariance is tested by s8lane2).
E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; J=$E93/jobs.jsonl; O=$E93/results/s8
source $E93/code/env_hybrid.sh
busy() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1)" && return 0
         [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -ge 1024 ]; }
until grep -q '"run_id": "E-0093-s8lane2", "event": "end"' $J; do sleep 300; done
G=
while [ -z "$G" ]; do
  for g in 2 1 4 5 6 0 3 7; do busy $g && continue; sleep 300; busy $g && continue; G=$g; break; done
  [ -n "$G" ] || sleep 300
done
export CUDA_VISIBLE_DEVICES=$G CUBLAS_WORKSPACE_CONFIG=:4096:8
echo "{\"run_id\": \"E-0093-s8wf\", \"event\": \"gpu\", \"gpu_ids\": \"$G\", \"where\": \"local:gpu$G\", \"t\": $(date +%s)}" >> $J
cd $E93; rc=0
for arm in kv2p kv4; do
  timeout 3600 python -u code/accept93hp_wf.py --arm $arm --n 1024 --bs '' --graph_bs 0 --out $O/acc_wf_$arm.json || rc=1; echo "lane93hp_wf: $arm rc $rc $(date -Is)"
done
exit $rc
