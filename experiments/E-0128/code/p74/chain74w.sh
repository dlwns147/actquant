#!/bin/bash
# p74 step 3: whole-plan JSD H7 DB7 HG7 H9 DB9, 32 windows, stride 16, K3 off; replay vs old path
cd /SSD/actquant_rloop/E-0128; export CUDA_VISIBLE_DEVICES=$1; mkdir -p p74/w
printf 'P_0_H7\nP_0_DB7\nP_0_HG7\nP_0_H9\nP_0_DB9\n' > p74/w/t_plans.txt
E74_REPLAY=1 bash code74/p74f.sh p74/w/t_plans.txt w1 32 16 p74/w/c_rep 0 > logs/p74_w1.log 2>&1
E74_REPLAY=0 bash code74/p74f.sh p74/w/t_plans.txt w0 32 16 p74/w/c_old 0 > logs/p74_w0.log 2>&1
echo W_DONE >> logs/p74_w0.log
