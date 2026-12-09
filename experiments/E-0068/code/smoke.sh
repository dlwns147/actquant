#!/bin/bash
# E-0068 smoke: every arm through the production runners on 2 items, writing to results/smoke/raw (never the full
# run's files). GSM8K: the 2 smoke TRAIN items (items68 smoke_ids), nothink greedy / sample 1K and think sample with
# the cap overridden to 2048 (smoke only). Long context: 2 items per task (smoke seeds, not the full run's seeds),
# all 7 arms. Each a detached job (code/job.sh); usage: bash code/smoke.sh <gpuA> <gpuB> <gpuC>
cd /SSD/actquant_rloop/work/rloop/experiments/E-0068
S=results/smoke/raw
mkdir -p $S/gsm $S/lc
A=$1; B=$2; C=$3
R="nothink:greedy:1024,nothink:sample:1024,think:sample:16384"
for x in a0:$A a1:$A a2:$A a3:$B a4:$B a5:$C a6:$C; do
  arm=${x%%:*}; g=${x##*:}
  bash code/job.sh E-0068-smoke-gsm-$arm $g 20 0 "python code/gsm68.py --arm $arm --runs $R --smoke --max_new_override 2048 --out $S/gsm" > /dev/null
done
bash code/job.sh E-0068-smoke-lc-mk64k $A 40 0 "python code/lc68.py --gen mk --L 65536 --n 2 --smoke --out $S/lc" > /dev/null
bash code/job.sh E-0068-smoke-lc-lk64k $B 40 0 "python code/lc68.py --gen lk --L 65536 --n 2 --smoke --out $S/lc" > /dev/null
bash code/job.sh E-0068-smoke-lc-mk16k $C 30 0 "python code/lc68.py --gen mk --L 16384 --n 2 --smoke --out $S/lc" > /dev/null
bash code/job.sh E-0068-smoke-lc-lk16k $C 30 0 "python code/lc68.py --gen lk --L 16384 --n 2 --smoke --out $S/lc" > /dev/null
