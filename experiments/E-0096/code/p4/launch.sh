#!/bin/bash
# p4 arm kv4norot_pace: shards 0/2 then 1/2 in sequence on one GPU (default 2), resume-safe, one detached job. timeout 6 h (cap 1 GPU-h for the launching call; the run itself continues).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0096 || exit 1
G=${1:-2}; O=/SSD/actquant_rloop/E-0096/p4/raw; mkdir -p $O
C="PYTHONPATH=\$E96/code/p4:\$PYTHONPATH; for k in 0 1; do timeout 21600 python -u \$E96/code/p4/run96p4.py --arm kv4 --out $O --sel all --mem_gib 88 --shard \$k/2 --tag _s\$k || exit 1; done"
bash code/job.sh E-0096-p4-run $G "$C"
