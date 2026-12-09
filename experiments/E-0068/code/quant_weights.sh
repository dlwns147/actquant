#!/bin/bash
# Prep (not an endpoint): E-0061's AWQ+GPTQ pipeline (code/awqgptq61.py, verbatim) on Qwen3.5-4B at W4 and W3, g128,
# gates in_proj_a / in_proj_b and norms BF16 as in E-0061 r2. Usage: bash code/quant_weights.sh <gpuW4> <gpuW3>
cd /SSD/actquant_rloop/work/rloop/experiments/E-0068
for b in 4 3; do
  [ $b = 4 ] && G=$1 || G=$2
  bash code/job.sh E-0068-prep-awqgptq-w$b $G 0 0 "python code/awqgptq61.py --bits $b --model \$M4B --outdir \$QW --meta results/qweights/w${b}_meta.json"
done
