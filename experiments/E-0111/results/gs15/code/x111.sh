#!/bin/bash
# E-0111 launcher (gs15 aqrl_main, one GPU per job). Launch + submitted lines -> experiments/E-0111/jobs.jsonl; end lines -> gs15 /SSD/actquant_rloop/E-0111/jobs.jsonl (pull copies them).
#   bash code/x111.sh push | run <run_id> <gpu> "<cmd>" | cpu "<cmd>" (tf5 env, foreground) | pull
set -u
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0111; SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"
case $1 in
  push) rsync -a --delete --exclude __pycache__ -e "$RS" $X/code/ gs02-gs15:/SSD/actquant_rloop/E-0111/code/;;
  run) RID=$2; G=$3; CMD=$4
       python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0111",event="launch",launched=a[2],where="gs15:aqrl_main",host="gs15",gpus=1,gpu_ids=a[3],gpu_type="RTXPro6000",log="gs15:/SSD/actquant_rloop/E-0111/logs/"+a[1]+".log",cmd=a[4],code_rev=a[5],status="running",note="end line: gs15 /SSD/actquant_rloop/E-0111/jobs.jsonl")))' "$RID" "$(date -Is)" "$G" "$CMD" "$(cd $X && find code -type f | grep -v __pycache__ | sort | xargs sha256sum | sha256sum | cut -c1-16)" >> $X/jobs.jsonl
       $SSH "docker exec -e ENVF=${ENVF:-env111.sh} aqrl_main bash /SSD/actquant_rloop/E-0111/code/job111.sh $RID $G '$CMD'" | tee -a $X/jobs.jsonl;;
  cpu) $SSH "docker exec aqrl_main bash -c 'source /SSD/actquant_rloop/work/rloop/experiments/E-0098/code/env.sh; export PYTHONPATH=/SSD/actquant_rloop/E-0111/code:\$PYTHONPATH; cd \$TF5; $2'";;
  pull) mkdir -p $X/results/gs15
        rsync -a --exclude '*.pt' --exclude triton --exclude vllm_cache --exclude '*.running' -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0111/ $X/results/gs15/;;
  *) echo "push | run RID GPU CMD | cpu CMD | pull";;
esac
