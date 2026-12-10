#!/bin/bash
# E-0093 step 8 lane (one GPU, cap 4 GPU-h). Waits until E-0093-s6lane AND E-0093-s7lane have taken their GPUs (priority of the
# earlier lanes), then for an EMPTY GPU that is not theirs (no compute process and < 1 GiB at two checks 300 s apart).
# 1. tiny model on GPU (CUDA kernels), both arms  2. acceptance Qwen3.5-4B kv2p / kv4, greedy 1,024, B 1/8/24 + graph at B 8
# 3. speed / peak at B 50, 32K caps: engine93hp eager / graph / fake-rotated, and bench93h (hyb93b + hybrid90 HF path), n 1,024.
E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; J=$E93/jobs.jsonl; O=$E93/results/s8
source $E93/code/env_hybrid.sh
busy() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1)" && return 0
         [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -ge 1024 ]; }
lg() { grep "\"run_id\": \"$1\", \"event\": \"gpu\"" $J | tail -1 | sed 's/.*"gpu_ids": "\([0-9]\)".*/\1/'; }
ended() { grep -q "\"run_id\": \"$1\", \"event\": \"end\"" $J || grep -q "\"run_id\": \"$1\", \"status\": \"\(done\|failed\)\"" $J; }
G=
while [ -z "$G" ]; do
  S6=$(lg E-0093-s6lane); S7=$(lg E-0093-s7lane)
  if { [ -n "$S6" ] || ended E-0093-s6lane; } && { [ -n "$S7" ] || ended E-0093-s7lane; }; then
    for g in 1 2 4 5 6 0 3 7; do
      [ "$g" = "$S6" ] || [ "$g" = "$S7" ] || [ "$g" = "$(lg E-0093-lane)" ] && continue
      busy $g && continue
      sleep 300; busy $g && continue
      [ "$g" = "$(lg E-0093-s6lane)" ] || [ "$g" = "$(lg E-0093-s7lane)" ] || [ "$g" = "$(lg E-0093-lane)" ] && continue
      G=$g; break
    done
  fi
  [ -n "$G" ] || sleep 300
done
export CUDA_VISIBLE_DEVICES=$G CUBLAS_WORKSPACE_CONFIG=:4096:8; mkdir -p $O
echo "lane93hp: GPU $G free at $(date -Is)"
echo "{\"run_id\": \"${RID:-E-0093-s8lane}\", \"event\": \"gpu\", \"gpu_ids\": \"$G\", \"where\": \"local:gpu$G\", \"t\": $(date +%s)}" >> $J
cd $E93; rc=0
for arm in kv2p kv4; do
  timeout 900 python -u code/accept93hp.py --tiny --device cuda --arm $arm --n 64 --out $O/tiny_cuda_$arm.json || { echo "lane93hp: tiny $arm FAILED"; exit 2; }
done
for arm in kv2p kv4; do
  timeout 3600 python -u code/accept93hp.py --arm $arm --n 1024 --bs 8,24 --graph_bs 8 --out $O/acc_$arm.json || rc=1; echo "lane93hp: accept $arm rc $rc $(date -Is)"
done
for m in eager graph fakeR; do
  timeout 1800 python -u code/bench93hp.py --arm kv2p --mode $m --n 1024 --out $O/bench_kv2p_$m.json || rc=1; echo "lane93hp: bench $m rc $rc $(date -Is)"
done
timeout 3600 python -u code/bench93h.py --n 1024 --bs 50 --out $O/bench93h_n1024.json || rc=1; echo "lane93hp: bench93h rc $rc $(date -Is)"
echo "lane93hp: done rc $rc $(date -Is)"; exit $rc
