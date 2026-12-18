#!/bin/bash
# E-0156 p2 chained worker: waits until p1's queue on GPU $1 has all its end lines, then runs queues/b2p2_$1.txt
G=$1; X=/SSD/actquant_rloop/E-0156; cd $X
n=$(wc -l < queues/main_$G.txt)
until [ $(grep "E-0156-acc156_" jobs.jsonl | grep "\"event\": \"end\"" | grep -c "\"gpu\": $G") -ge $n ]; do sleep 120; [ -e STOP ] && exit 0; done
OUT=acc156p2 bash code/p156.sh $G queues/p2_$G.txt
