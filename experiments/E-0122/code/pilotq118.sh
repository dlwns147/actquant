#!/bin/bash
# E-0118 p1 queue driver (bg helper): launches the remaining pilot chains as gs15 GPUs 2 / 0 / 1 free up (calib / extension screen end).
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0118
I=items/pilot118.json; R="python -u code/run118.py --items $I --out pilot --util 0.9 --max-seqs 96"
bash $X/code/later118.sh 2 E-0118-pil-g2 "$R --arm SPK --mb 160 --k 0 --tag m160k0; $R --arm PK --mb 64 --k 0 --tag m64k0" &
bash $X/code/later118.sh 0 E-0118-pil-g0 "$R --arm SPK --mb 160 --k 1 --tag m160k1; $R --arm PK --mb 64 --k 1 --tag m64k1" &
bash $X/code/later118.sh 1 E-0118-pil-g1 "$R --arm SPK --mb 160 --k 2 --tag m160k2; $R --arm PK --mb 64 --k 2 --tag m64k2" &
wait
