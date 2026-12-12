#!/bin/bash
# bash x109.sh push | run <run_id> <gpu> "<cmd>" | sh "<cmd>"
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0109; SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"
case $1 in
 push) rsync -a -e "$RS" $X/code/ gs02-gs15:/SSD/actquant_rloop/E-0109/code/;;
 run) RID=$2; G=$3; CMD=$4
  echo "{\"run_id\":\"$RID\",\"exp\":\"E-0109\",\"event\":\"launch\",\"launched\":\"$(date -Is)\",\"where\":\"gs15:aqrl_main\",\"gpu_ids\":\"$G\",\"cmd\":\"$CMD\",\"log\":\"gs15:/SSD/actquant_rloop/E-0109/logs/$RID.log\",\"status\":\"running\"}" >> $X/jobs.jsonl
  $SSH "docker exec aqrl_main bash /SSD/actquant_rloop/E-0109/code/job109.sh $RID $G '$CMD'" | tee -a $X/jobs.jsonl;;
 sh) $SSH "docker exec aqrl_main bash -c '$2'";;
esac
