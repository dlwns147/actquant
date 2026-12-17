#!/bin/bash
# p74 step 3b: old path K3 off (rerun), then replay K3 on (+ S_0_0_32 fp32-state K3 baseline)
cd /SSD/actquant_rloop/E-0128; export CUDA_VISIBLE_DEVICES=$1; mkdir -p p74/w
rm -f p74/done/w0_s16 p74/done/wk_s16
E74_REPLAY=0 bash code74/p74f.sh p74/w/t_plans.txt w0 32 16 p74/w/c_old 0 > logs/p74_w0.log 2>&1
printf 'P_0_H7\nP_0_DB7\nP_0_HG7\nP_0_H9\nP_0_DB9\nS_0_0_32\n' > p74/w/t_plansk.txt
E74_REPLAY=1 bash code74/p74f.sh p74/w/t_plansk.txt wk 32 16 p74/w/c_repk 1 > logs/p74_wk.log 2>&1
echo K_DONE >> logs/p74_wk.log
