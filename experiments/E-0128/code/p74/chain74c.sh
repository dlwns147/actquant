#!/bin/bash
# p74 cell smoke (A0 separate, then cells) on GPU $1
cd /SSD/actquant_rloop/E-0128; export CUDA_VISIBLE_DEVICES=$1; rm -f p74/done/smc_s16
printf 'S_12_0_2\nS_12_0_3\nS_12_0_4\nS_12_0_16\nS_0_0_2\nS_0_0_4\n' > p74/smoke/t_cells.txt
( time E74_REPLAY=1 bash code74/p74f.sh p74/smoke/t_cells.txt smc 16 16 p74/smoke/cc 0 A0 ) > logs/p74_smc.log 2>&1
echo SMC_DONE >> logs/p74_smc.log
