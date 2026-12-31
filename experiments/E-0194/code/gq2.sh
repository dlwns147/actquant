#!/bin/bash
# gq2.sh: step 368 cells r60 F, u60 F E W; step 367 r50 B; then the tables of 4K .60, 8K .60, 4K .50
cd $(dirname $0); bash ga367.sh end 60 r F; bash ga367.sh end 60 u F,E,W; for a in "60 r F" "60 u F" "60 u E" "60 u W" "50 r B"; do bash ga367.sh grade $a; done
bash ga367.sh read 60 r --lead X --arms X,N,F,H,I,B; bash ga367.sh read 60 u --lead X --arms X,N,F,E,W; bash ga367.sh read 50 r --lead X --arms X,B
