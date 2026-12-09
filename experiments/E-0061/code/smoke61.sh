#!/bin/bash
# E-0061 r2 smoke: 2 items x 4 tasks x 3 cells (w16_kv16_bf16, w4_kv4_s8ef, w2_kv2_s8ef) through the production runners and
# finalize61 into results/smoke/. Usage (inside the experiment folder, env sourced): bash code/smoke61.sh <gpuA> <gpuB>
set -u
cd /SSD/actquant_rloop/work/rloop/experiments/E-0061
source code/env61.sh
C=w16_kv16_bf16,w4_kv4_s8ef,w2_kv2_s8ef
S=results/smoke
mkdir -p $S
(CUDA_VISIBLE_DEVICES=$1 python code/run61.py --task mkniah16k --cells $C --seed 61101 --n 2 --out $S > $S/mk.log 2>&1; echo "mk rc $?"
 CUDA_VISIBLE_DEVICES=$1 python code/gsm61.py --cells $C --n 2 --bs 2 --out $S > $S/gsm.log 2>&1; echo "gsm rc $?") &
P1=$!
(CUDA_VISIBLE_DEVICES=$2 python code/run61.py --task lookup8k --cells $C --seed 61001 --n 2 --out $S > $S/lk.log 2>&1; echo "lk rc $?"
 CUDA_VISIBLE_DEVICES=$2 python code/ppl61.py --cells $C --windows 2 --out $S > $S/ppl.log 2>&1; echo "ppl rc $?") &
P2=$!
wait $P1 $P2
python code/finalize61.py --rows $S --dest $S --expect 0 > $S/finalize.log 2>&1; echo "finalize rc $?"
