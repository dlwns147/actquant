#!/bin/bash
# E-0116 launcher: push | run <rid> <gpu> "<cmd>" | pull   (gs15 aqrl_main)
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0116; SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"
case $1 in
  push) $SSH "mkdir -p /SSD/actquant_rloop/E-0116/items"; rsync -a --delete --exclude __pycache__ -e "$RS" $X/code/ gs02-gs15:/SSD/actquant_rloop/E-0116/code/
        rsync -a -e "$RS" $X/../E-0113/results/items/calib113.json $X/../E-0113/results/items/thr113.json gs02-gs15:/SSD/actquant_rloop/E-0116/items/;;
  run) python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0116",event="launch",launched=a[2],where="gs15:aqrl_main",gpu_ids=a[3],gpu_type="RTXPro6000",cmd=a[4],status="running")))' "$2" "$(date -Is)" "$3" "$4" >> $X/jobs.jsonl
       $SSH "docker exec aqrl_main bash /SSD/actquant_rloop/E-0116/code/job116.sh $2 $3 '$4'" | tee -a $X/jobs.jsonl;;
  pull) rsync -a --exclude triton --exclude vllm_cache -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0116/ $X/results/gs15/;;
esac
