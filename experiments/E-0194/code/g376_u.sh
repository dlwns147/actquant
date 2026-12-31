#!/bin/bash
# g376_u.sh RATIO RIVALS : grade 8K arm Op (step 376), read against RIVALS and against X
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code
bash ga376.sh grade $1 u Op && bash ga376.sh read $1 u --lead Op --arms Op,$2 && bash ga376.sh read $1 u --lead X --arms X,Op
