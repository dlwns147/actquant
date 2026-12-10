#!/bin/bash
# quant.sh: two builds, one per GPU (0, 2): E-0081's awqclip76.py with --clip none / std. 4 bits, g128.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0086 || exit 1
setsid nohup bash code/step.sh E-0086-quant-awqonly 0 "python code/awqclip76.py --bits 4 --group 128 --clip none --model \$M4B --outdir \$QROOT/w4-awqonly --meta results/qweights/w4-awqonly.json" > results/logs/lane_q1.out 2>&1 &
setsid nohup bash code/step.sh E-0086-quant-awqclipstd 2 "python code/awqclip76.py --bits 4 --group 128 --clip std --model \$M4B --outdir \$QROOT/w4-awqclipstd --meta results/qweights/w4-awqclipstd.json" > results/logs/lane_q2.out 2>&1 &
sleep 1
