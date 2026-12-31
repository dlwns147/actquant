#!/bin/bash
# gq1b.sh: B of 4K .60, then the 16K .50 table (G graded by gq1.sh's container process, again if missing)
cd $(dirname $0); F=/login2-data/leesangjun/.ssh/origin.conf
while ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 ps -eo args" | grep -q "^python3 -u g367.py"; do sleep 5; done
bash ga367.sh grade 50 v G; bash ga367.sh grade 60 r B; bash ga367.sh read 50 v --lead X --arms X,N,A,H,I,G; bash ga367.sh read 60 r --lead X --arms X,B
