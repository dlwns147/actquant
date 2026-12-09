#!/bin/bash
# E-0063 full dev run: 40 GSM8K-train dev items x 6 arms, bs 40, cap 4096. Two detached jobs, arms run one after
# another inside each job so every arm's throughput is measured alone on its GPU.  usage: launch.sh <gpuA> <gpuB>
GA=${1:-7}; GB=${2:-2}
cd /SSD/actquant_rloop/work/rloop
C=experiments/E-0063/code; R=/SSD/actquant_rloop/work/rloop/experiments/E-0063/results
run() { echo "python run_dev.py --arm $1 --model \$M4B --dev $R/dev_ids.json --n 40 --bs 40 --stats $R/state_stats.json --pace_bits 6.4375 --out $R/full/dev_$1.jsonl"; }
bash $C/job.sh E-0063-full-a $GA "cd $C && $(run rtn8) && $(run weyl8) && $(run weyl644)"
bash $C/job.sh E-0063-full-b $GB "cd $C && $(run ef8) && $(run ef62) && $(run pace48)"
