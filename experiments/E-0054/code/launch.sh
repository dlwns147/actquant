#!/bin/bash
# E-0054 full run: exactly the registered arms, each a detached job (code/job.sh: jobs.jsonl lines, START/EXIT stamps)
# on gs15 GPU 3 (4B) or GPU 4 (2B).
#  GSM8K 200 problems x {fp, kv4, s8, s8ef} x {4b, 2b} (hybridquant scripts/run_gsm8k.py, published settings)
#  NIAH 16K 50 prompts x {fp, kv2} then PACE 32K PPL {none, pace48} per model
#  trace NLL 50 E-0049 items x {fp, gga4, stepquant4} on 4B (2 shards)
J=/SSD/actquant_rloop/work/rloop/experiments/E-0054/code/job.sh
mkdir -p /SSD/actquant_rloop/work/rloop/experiments/E-0054/results/{gsm8k,niah,pace,trace,logs}
for M in 4b 2b; do
  [ $M = 4b ] && G=3 || G=4
  for A in fp kv4 s8 s8ef; do
    bash $J E-0054-gsm8k-$M-$A $G "python \$HQ/scripts/run_gsm8k.py --config \$E54/code/configs/gsm8k_${M}_${A}.yaml"
  done
  MP='$M4B'; [ $M = 2b ] && MP='$M2B'
  bash $J E-0054-niah-pace-$M $G "python \$HQ/scripts/run_niah.py --config \$E54/code/configs/niah_${M}.yaml && python \$E54/code/pace_ppl.py --model $MP --out \$E54/results/pace/$M.jsonl"
done
for K in 0 1; do
  bash $J E-0054-trace-4b-s$K 3 "python \$E54/code/trace_nll.py --model \$M4B --n_items 50 --shard $K --n_shards 2 --out \$E54/results/trace/4b_s$K.jsonl"
done
