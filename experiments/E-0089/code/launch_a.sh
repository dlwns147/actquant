#!/bin/bash
# E-0089 phase A (brief: the two arms that cannot change): fp16 and uniform W4+KV2 on the 200 items, thinking, 16K cap, each arm in two
# shards (items[k::2]) -> 4 detached jobs on GPUs 1, 2, 4, 5. Resumable (finished items skipped). Each job limited to 3 h (timeout): <= 12 GPU-h.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0089
L() { bash code/job.sh E-0089-A-$1-s$2 $3 "timeout 10800 python \$E89/code/run89.py --arm $1 --shard $2/2 --out \$RAW"; }
L fp16 0 1
L fp16 1 2
L w4kv2 0 4
L w4kv2 1 5
