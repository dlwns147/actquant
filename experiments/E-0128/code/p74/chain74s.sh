#!/bin/bash
# p74 smoke chain (container). waits for a free GPU among 4 5 7 (<100 MiB twice, 40 s apart), then runs the smoke sequence on it.
cd /SSD/actquant_rloop/E-0128; mkdir -p logs p74/smoke
W=code74/p74f.sh
G=""
while [ -z "$G" ]; do
  for g in 4 5 7; do
    u1=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "$u1" -lt 100 ]; then sleep 40; u2=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits); [ "$u2" -lt 100 ] && { G=$g; break; }; fi
  done
  [ -z "$G" ] && sleep 60
done
echo "GPU $G $(date)" > p74/smoke/gpu.txt
export CUDA_VISIBLE_DEVICES=$G
printf 'P_0_H7\n' > p74/smoke/t_h7.txt
printf 'S_12_0_2\nS_12_0_3\nS_12_0_4\nS_12_0_16\nS_0_0_2\nS_0_0_4\n' > p74/smoke/t_cells.txt
P74_DJ=0,8,17 P74_DUMP=p74/smoke/d1.pt  E74_REPLAY=1 bash $W p74/smoke/t_h7.txt sm1 2 1  p74/smoke/c1  0 > logs/p74_sm1.log 2>&1
P74_DJ=0,8,17 P74_DUMP=p74/smoke/d16.pt E74_REPLAY=1 bash $W p74/smoke/t_h7.txt sm16 2 16 p74/smoke/c16 0 > logs/p74_sm16.log 2>&1
P74_DJ=0,8,17 P74_DUMP=p74/smoke/d16o.pt E74_REPLAY=0 bash $W p74/smoke/t_h7.txt sm16o 2 16 p74/smoke/c16o 0 > logs/p74_sm16o.log 2>&1
E74_REPLAY=1 bash $W p74/smoke/t_cells.txt smc 16 16 p74/smoke/cc 0 A0 > logs/p74_smc.log 2>&1
echo SMOKE_DONE > p74/smoke/done
