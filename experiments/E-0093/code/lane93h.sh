#!/bin/bash
# E-0093 step 7 lane (one GPU). Waits for an EMPTY GPU (no compute process and < 1 GiB at two checks 300 s apart), never the GPU
# of E-0093-lane or E-0093-s6lane, and none of 0 / 3 / 7 before E-0093-lane has taken its GPU (priority of the earlier lanes).
# Then: 1. tiny model on GPU (Triton path), both arms  2. acceptance Qwen3.5-4B bf16 and kv2p, B 1/8/24/40, greedy 1,024
# 3. bench93h (engine vs HF hybrid path, B 50, 32K alloc). Exit 0 only if all passed.
E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; J=$E93/jobs.jsonl; O=$E93/results/s7
source $E93/code/env_hybrid.sh
busy() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1)" && return 0
         [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -ge 1024 ]; }
lg() { grep "\"run_id\": \"$1\", \"event\": \"gpu\"" $J | tail -1 | sed 's/.*"gpu_ids": "\([0-9]\)".*/\1/'; }
G=
while [ -z "$G" ]; do
  L=$(lg E-0093-lane); S=$(lg E-0093-s6lane)
  for g in 1 2 4 5 6 0 3 7; do
    [ "$g" = "$L" ] || [ "$g" = "$S" ] && continue
    [ -z "$L" ] && case $g in 0|3|7) continue;; esac
    [ -z "$S" ] && continue
    busy $g && continue
    sleep 300; busy $g && continue
    [ "$g" = "$(lg E-0093-lane)" ] || [ "$g" = "$(lg E-0093-s6lane)" ] && continue
    G=$g; break
  done
  [ -n "$G" ] || sleep 300
done
export CUDA_VISIBLE_DEVICES=$G CUBLAS_WORKSPACE_CONFIG=:4096:8; mkdir -p $O
echo "lane93h: GPU $G free at $(date -Is)"
echo "{\"run_id\": \"E-0093-s7lane\", \"event\": \"gpu\", \"gpu_ids\": \"$G\", \"where\": \"local:gpu$G\", \"t\": $(date +%s)}" >> $J
cd $E93; rc=0
for arm in kv2p bf16; do
  E93H_SMALL=1 timeout 900 python -u code/accept93h.py --tiny --device cuda --arm $arm --n 64 --out $O/tiny_cuda_$arm.json || { echo "lane93h: tiny $arm FAILED"; exit 2; }
done
for arm in kv2p bf16; do
  timeout 3600 python -u code/accept93h.py --arm $arm --n 1024 --bs 1,8,24,40 --out $O/acc_$arm.json || rc=1; echo "lane93h: accept $arm rc $rc $(date -Is)"
done
timeout 3600 python -u code/bench93h.py --n 2048 --bs 50 --out $O/bench93h.json || rc=1; echo "lane93h: bench rc $rc $(date -Is)"
echo "lane93h: done rc $rc $(date -Is)"; exit $rc
