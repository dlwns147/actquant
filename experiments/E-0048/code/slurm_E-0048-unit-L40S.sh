#!/bin/bash
s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"
bash /login2-data/leesangjun/sbatch/actquant/tf5_job.sh "export TORCH_CUDA_ARCH_LIST=8.9 KIVI_PACKED_BUILD=/NAS/SJ/actquant/rloop/experiments/E-0048/results/tmp/kbuild && cd /NAS/SJ/actquant/search_tf5 && python3 -u /NAS/SJ/actquant/rloop/experiments/E-0048/code/test_kernels.py --out /NAS/SJ/actquant/rloop/experiments/E-0048/results/smoke/unit_L40S"
rc=$?; e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"E-0048-unit-L40S\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0048/jobs.jsonl
exit $rc
