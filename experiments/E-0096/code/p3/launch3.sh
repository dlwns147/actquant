#!/bin/bash
# p3 full run: 4 fp traces (tf3.py default rule: first 4 rows of items.json order with 8000 <= tokens <= 16000, stopped), all 7 variants, two jobs on the assigned GPUs 2 / 4.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0096 || exit 1
O=/SSD/actquant_rloop/work/rloop/experiments/E-0096/results/p3/full
bash code/p3/lane3.sh E-0096-p3-a 2 $O 0 eng_fp hf_pad_pace fp hf_one_pace:91 hf_one_pace:309 hf_one_pace:407 hf_one_pace:427
bash code/p3/lane3.sh E-0096-p3-b 4 $O 0 eng_pace hf_pad_fp hf_one_fp:91 hf_one_fp:309 hf_one_fp:407 hf_one_fp:427
