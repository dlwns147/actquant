#!/bin/bash
# E-0125 launcher: push | run <rid> <gpu> "<cmd>" | sh "<cmd>" | pull   (gs15 aqrl_main; job lines -> experiments/E-0125/jobs.jsonl and gs15 /SSD/actquant_rloop/E-0125/jobs.jsonl)
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0125; SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"
case $1 in
  push) $SSH "mkdir -p /SSD/actquant_rloop/E-0125/logs"; rsync -a --delete --exclude __pycache__ -e "$RS" $X/code/ gs02-gs15:/SSD/actquant_rloop/E-0125/code/
        rsync -a -e "$RS" $X/plans/ gs02-gs15:/SSD/actquant_rloop/E-0125/plans/;;
  run) python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0125",event="launch",launched=a[2],where="gs15:aqrl_main",gpu_ids=a[3],gpu_type="RTX PRO 6000",cmd=a[4])))' "$2" "$(date -Is)" "$3" "$4" >> $X/jobs.jsonl
       $SSH "docker exec -d aqrl_main bash /SSD/actquant_rloop/E-0125/code/job125.sh $2 $3 '$4'";;
  pull) rsync -a --exclude triton_cache --exclude vllm_cache --exclude '*.pt' --exclude '*_pm.jsonl' -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0125/ $X/results/gs15/;;
esac
