#!/bin/bash
# E-0089 phase B (prereg locked): the arms buildable from the project's stored data (results/picks/arms.json): w4kv4 (T_hi arm 1 = arms 4, 5),
# w4kv3 (T_mid arm 1 = arm 5), knap_lo / grid_lo (T_lo knapsack / grid = E-0085's 5.155 picks). 200 items each, two shards (items[k::2]),
# 8 arm-shards chained inside one detached job per GPU. GPUs 1, 2, 4, 5 start after their phase-A job's log has its EXIT line (waited for inside
# the job, never on a pid); GPU 6 after the W4+KV3 smoke. GPU 7 is held by E-0090 since 12-10 ~09:37 and is not used.
# Each arm-shard limited to 2 h (timeout): <= 16 GPU-h; with phase A (<= 12) the total stays <= 28 GPU-h (cap 30).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0089
[ "$(sha256sum prereg.md | cut -c1-64)" = "$(tr -d ' \n' < prereg.lock | cut -c1-64)" ] || { echo "prereg.lock missing or stale: not launching"; exit 3; }
LG=$PWD/results/logs
L() {  # L <gpu> <log to wait for> <arm:shard> ...
  local G=$1 W=$2; shift 2; local C="timeout 7200 bash -c 'while ! grep -q ^EXIT $W; do sleep 60; done'; rc=0"
  for x in "$@"; do C="$C; timeout 7200 python \$E89/code/run89.py --arm ${x%:*} --shard ${x#*:}/2 --out \$RAW || rc=1"; done
  bash code/job.sh E-0089-B-g$G $G "$C; (exit \$rc)"
}
L 6 $LG/E-0089-smoke-w4kv3b.log knap_lo:0 grid_lo:0
L 1 $LG/E-0089-A-fp16-s0.log w4kv4:0 knap_lo:1
L 2 $LG/E-0089-A-fp16-s1.log w4kv4:1 grid_lo:1
L 4 $LG/E-0089-A-w4kv2-s0.log w4kv3:0
L 5 $LG/E-0089-A-w4kv2-s1.log w4kv3:1
