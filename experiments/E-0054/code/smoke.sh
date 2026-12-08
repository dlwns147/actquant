#!/bin/bash
# E-0054 smoke for one model on the GPU in CUDA_VISIBLE_DEVICES: sanity, GSM8K 5 problems x 4 cells (parallel),
# NIAH 16K 5 prompts x 2 cells, PACE 32K 1 window (none, pace48), and (4b) trace NLL 2 items x 3 arms.
M=$1   # 4b | 2b
source /SSD/actquant_rloop/work/rloop/experiments/E-0054/code/env.sh
[ $M = 4b ] && MP=$M4B || MP=$M2B
S=$E54/results/smoke; mkdir -p $S/gsm8k $S/niah $S/pace $S/trace
cd /SSD/actquant_rloop/work/rloop
python $E54/code/sanity.py --model $MP --out $S/sanity_$M.jsonl || exit 11
pids=""
for A in fp kv4 s8 s8ef; do
  python $HQ/scripts/run_gsm8k.py --config $E54/code/configs/gsm8k_${M}_${A}.yaml --n-problems 5 --batch-size 5 \
     --out $S/gsm8k/${M}_${A}.jsonl > $S/gsm8k/${M}_${A}.log 2>&1 & pids="$pids $!"
done
python $HQ/scripts/run_niah.py --config $E54/code/configs/niah_${M}.yaml --n-per-depth 1 --out $S/niah/$M.jsonl > $S/niah/$M.log 2>&1 || exit 12
python $E54/code/pace_ppl.py --model $MP --windows 1 --out $S/pace/$M.jsonl > $S/pace/$M.log 2>&1 || exit 13
if [ $M = 4b ]; then
  python $E54/code/trace_nll.py --model $MP --n_items 2 --max_gen 256 --out $S/trace/$M.jsonl > $S/trace/$M.log 2>&1 || exit 14
fi
rc=0; for p in $pids; do wait $p || rc=15; done
exit $rc
