#!/bin/bash
# E-0126 gs15 launcher (D-102: gs15 GPU 7 = speed work, shared with E-0125, one job at a time, < 1 GB before launch). Copy of E-0098 x22.sh.
#   bash code/x126.sh push                        code/ -> gs15 /SSD/actquant_rloop/E-0126/code ; E-0121 plans -> /SSD/actquant_rloop/E-0126/plans ; dump
#   bash code/x126.sh run <run_id> <gpu> "<cmd>"  detached job in aqrl_main (job126.sh: refuses a busy GPU); launch line here, started / end on gs15 copy
#   bash code/x126.sh pull                        gs15 /SSD/actquant_rloop/E-0126 (no .pt) -> results/gs15 ; gs15 jobs.jsonl end lines -> jobs.jsonl
set -u
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0126; SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"; G=/SSD/actquant_rloop/E-0126
R=/login2-data/leesangjun/SJ/actquant/rloop/experiments
case $1 in
  push) $SSH "mkdir -p $G/plans $G/dump $G/logs"
        rsync -a --delete --exclude __pycache__ -e "$RS" $X/code/ gs02-gs15:$G/code/
        rsync -a -e "$RS" $R/E-0121/results/plans/plan_S20.pt $R/E-0121/results/plans/plan_S30.pt $R/E-0121/results/anchors/plan_J128L16.pt $R/E-0121/results/anchors/plan_J96L8.pt gs02-gs15:$G/plans/
        [ -d $X/plans ] && rsync -a -e "$RS" $X/plans/ gs02-gs15:$G/plans/
        rsync -a -e "$RS" /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0126/dump/first.pt gs02-gs15:$G/dump/;;
  run) RID=$2; GPU=$3; CMD=$4
       python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0126",event="launch",launched=a[2],where="gs15:aqrl_main",host="gs15",gpus=1,gpu_ids=a[3],gpu_type="RTX PRO 6000",log="gs15:/SSD/actquant_rloop/E-0126/logs/"+a[1]+".log",cmd=a[4],code_rev=a[5],status="running",note="started / end lines in the gs15 copy /SSD/actquant_rloop/E-0126/jobs.jsonl (pull copies them)")))' "$RID" "$(date -Is)" "$GPU" "$CMD" "$(cd $X && find code -type f | grep -v __pycache__ | sort | xargs sha256sum | sha256sum | cut -c1-16)" >> $X/jobs.jsonl
       $SSH "docker exec aqrl_main bash $G/code/job126.sh $RID $GPU '$CMD'";;
  pull) mkdir -p $X/results/gs15
        rsync -a --exclude '*.pt' --exclude dump --exclude code --exclude triton -e "$RS" gs02-gs15:$G/ $X/results/gs15/
        python3 - $X <<'PY'
import json, sys
X = sys.argv[1]; have = set(l for l in open(X + '/jobs.jsonl'))
new = [l for l in open(X + '/results/gs15/jobs.jsonl') if l not in have and '"event": "launch"' not in l] if __import__('os').path.exists(X + '/results/gs15/jobs.jsonl') else []
open(X + '/jobs.jsonl', 'a').writelines(new); print('copied', len(new), 'lines')
PY
        ;;
  *) echo "push | run RID GPU CMD | pull";;
esac
