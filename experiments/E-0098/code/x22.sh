#!/bin/bash
# exec_22 launcher (copy of x20.sh; same e98u_code dir, outputs x22) (gs15 aqrl_main, one GPU). Writes the launch line to the CLUSTER jobs.jsonl too (job19.sh writes launch / pid / end lines to the gs15 copy).
#   bash code/x19.sh push                       code/ -> gs15 /SSD/actquant_rloop/work/e98u_code/code
#   bash code/x19.sh run <run_id> <gpu> "<cmd>" (cmd runs in $TF5 with env_x19.sh; outputs under /SSD/actquant_rloop/E-0098/x22/)
#   bash code/x19.sh pull                       gs15 /SSD/actquant_rloop/E-0098/x22/ + logs -> results/exec_22/gs15/
set -u
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0098; SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"
case $1 in
  push) rsync -a --delete --exclude __pycache__ -e "$RS" $X/code/ gs02-gs15:/SSD/actquant_rloop/work/e98u_code/code/;;
  run) RID=$2; G=$3; CMD=$4
       python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0098",event="launch",launched=a[2],where="gs15:aqrl_main",host="gs15",gpus=1,gpu_ids=a[3],gpu_type="RTXPro6000",log="gs15:/SSD/actquant_rloop/work/rloop/experiments/E-0098/results/logs/"+a[1]+".log",cmd=a[4],code_rev=a[5],status="running",note="end line is written to the gs15 copy of jobs.jsonl")))' "$RID" "$(date -Is)" "$G" "$CMD" "$(cd $X && find code -type f | grep -v __pycache__ | sort | xargs sha256sum | sha256sum | cut -c1-16)" >> $X/jobs.jsonl
       $SSH "docker exec aqrl_main bash /SSD/actquant_rloop/work/e98u_code/code/job19.sh $RID $G '$CMD'";;
  pull) mkdir -p $X/results/exec_22/gs15
        rsync -a --exclude '*.pt' -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0098/x22/ $X/results/exec_22/gs15/
        rsync -a -e "$RS" --include 'E-0098-x22-*' --exclude '*' gs02-gs15:/SSD/actquant_rloop/work/rloop/experiments/E-0098/results/logs/ $X/results/logs/;;
  *) echo "push | run RID GPU CMD | pull";;
esac
