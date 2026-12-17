#!/bin/bash
# p74 step 2: single-head costs, 4 layers x 4 heads x widths 2,3,4, 32 windows, replay path, K3 off, stride 16, GPU $1
cd /SSD/actquant_rloop/E-0128; export CUDA_VISIBLE_DEVICES=$1; mkdir -p p74/g
for j in 0 6 12 18; do for h in 0 1 2 3; do for w in 2 3 4; do echo S_${j}_${h}_$w; done; done; done > p74/g/t_cells.txt
( time E74_REPLAY=1 bash code74/p74f.sh p74/g/t_cells.txt g1 32 16 p74/g/c_kvoff 0 A0 ) > logs/p74_g1.log 2>&1
echo G_DONE >> logs/p74_g1.log
