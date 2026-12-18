#!/bin/bash
# E-0156 p3 chained worker: GPU $1 waits until p2's queue on that GPU has all its end lines (GPUs 5 / 6: no p2 queue, start now), then takes jobs from the shared list queues/p3_all.txt (claims/ dedupes)
G=$1; X=/SSD/actquant_rloop/E-0156; cd $X
if [ -e queues/p2_$G.txt ]; then n=$(wc -l < queues/p2_$G.txt)
  until [ $(grep "E-0156-acc156p2_" jobs.jsonl | grep "\"event\": \"end\"" | grep -c "\"gpu\": $G") -ge $n ]; do sleep 120; [ -e STOP ] && exit 0; done; fi
OUT=acc156p3 bash code_p3/p156p3.sh $G queues/p3_all.txt
