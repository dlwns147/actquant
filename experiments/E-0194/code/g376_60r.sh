#!/bin/bash
# grade 4K .60 arm Op (step 376) and read it against the frozen rivals N,F,H,I and against X
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code
bash ga376.sh grade 60 r Op && bash ga376.sh read 60 r --lead Op --arms Op,N,F,H,I && bash ga376.sh read 60 r --lead X --arms X,Op
