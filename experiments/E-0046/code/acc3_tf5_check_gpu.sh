#!/bin/bash
# E-0046 acceptance (3), runs on gs15 via tools/gs15/run.sh (stack tf5, cwd /NAS/SJ/actquant/search_tf5): E-0045's
# unchanged check_gpu.py (bf16 matmul, SDPA, KIVI CUDA + Triton kernel unit tests) -> E-0046/results/acc3/check_gpu_tf5.json
python3 -u /NAS/SJ/actquant/rloop/experiments/E-0045/code/check_gpu.py /NAS/SJ/actquant/rloop/experiments/E-0046/results/acc3/check_gpu_tf5.json
