#!/bin/bash
# p71 chain (container). one GPU.
cd /SSD/actquant_rloop/E-0128
W=code71/p71f.sh
bash $W teach 128 >/dev/null 2>&1 ; ls p69/A432/teacher.pt >/dev/null && cp -n p69/A432/teacher.pt p71/teacher_s128.pt
bash $W teach 16 > logs/p71_teach16.log 2>&1
bash $W cells p71/tags/whole.txt whole 64 128 p71/cells_s128 > logs/p71_whole128.log 2>&1
bash $W cells p71/tags/whole.txt whole 64 16 p71/cells_s16 > logs/p71_whole16.log 2>&1
for j in $(seq 0 23); do bash $W cells p71/tags/tags_L$j.txt L$j 32 16 p71/cells_s16 > logs/p71_L${j}_s16.log 2>&1; done
echo CHAIN_DONE > p71/chain_done
