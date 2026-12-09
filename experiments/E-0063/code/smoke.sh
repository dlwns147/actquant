#!/bin/bash
# E-0063 smoke: 1 dev item x 6 arms, production run_dev.py, cap 4096, GPU $1 (all six as separate jobs).
G=${1:-7}
cd /SSD/actquant_rloop/work/rloop
C=experiments/E-0063/code; R=/SSD/actquant_rloop/work/rloop/experiments/E-0063/results
for arm in rtn8 weyl8 ef8 ef62 pace48 weyl644; do
  bash $C/job.sh E-0063-smoke-$arm $G "cd $C && python run_dev.py --arm $arm --model \$M4B --dev $R/dev_ids.json --n 1 --bs 1 --stats $R/state_stats.json --pace_bits 6.4375 --out $R/smoke/dev_$arm.jsonl"
done
