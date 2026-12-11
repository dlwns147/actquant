#!/bin/bash
s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"
bash /login2-data/leesangjun/sbatch/actquant/tf5_job.sh "export TORCH_CUDA_ARCH_LIST=8.9 KIVI_PACKED_BUILD=/NAS/SJ/actquant/rloop/experiments/E-0048/results/tmp/kbuild && cd /NAS/SJ/actquant/search_tf5 && python3 -u /NAS/SJ/actquant/rloop/experiments/E-0048/code/bench.py --out /NAS/SJ/actquant/rloop/experiments/E-0048/results/bench_L40S --lengths 16384,32768 --e2e-lengths 16384 --e2e-arms fake,old,new,old,new"
rc=$?; e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"E-0048-bench-L40S\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0048/jobs.jsonl
exit $rc
