#!/bin/bash
# E-0105 gs15 launcher (from E-0098 x13.sh / job13.sh). Container aqrl_main, one GPU per run, only a GPU with no process and < 1 GiB used.
#   bash code/x105.sh push                      code/ -> gs15 /SSD/actquant_rloop/E-0105/code (+ E-0100 arms100.py -> E-0105/e100; inputs -> /SSD/actquant_rloop/E-0105/results)
#   bash code/x105.sh run <run_id> <gpu> "<cmd>" code/job105.sh in aqrl_main: cmd runs in $TF5 after env_x13.sh (engine98i code copy e98i_code), E105 / E100C set; launch + submitted (pid) lines -> cluster jobs.jsonl
#   bash code/x105.sh pull                      gs15 /SSD/actquant_rloop/E-0105/{raw,smoke,logs,jobs_gs15.jsonl} -> /data-store1/.../E-0105/gs15/ (raw) and results/logs/
set -u
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0105; SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"; G15=/SSD/actquant_rloop/E-0105; CC=$G15
case $1 in
  push) $SSH "mkdir -p $G15/code $G15/e100 $G15/results $G15/logs $G15/raw"
        rsync -a --delete --exclude __pycache__ -e "$RS" $X/code/ gs02-gs15:$CC/code/
        rsync -a -e "$RS" $X/../E-0100/code/arms100.py gs02-gs15:$CC/e100/
        rsync -a -e "$RS" $X/results/items105.json $X/results/items_smoke.json $X/results/s5_prefix.json gs02-gs15:$G15/results/;;
  run) RID=$2; G=$3; CMD=$4; LOG=$G15/logs/$RID.log
       REV=$(cd $X && find code -type f | grep -v __pycache__ | sort | xargs sha256sum | sha256sum | cut -c1-16)
       PID=$($SSH "docker exec aqrl_main bash $G15/code/job105.sh $RID $G '$CMD'")
       case "$PID" in ''|*[!0-9]*) echo "not launched: $PID"; exit 1;; esac
       python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0105",event="launch",launched=a[2],where="gs15:aqrl_main",host="gs15",gpus=1,gpu_ids=a[3],gpu_type="RTXPro6000",log="gs15:"+a[6],cmd=a[4],code_rev=a[5],status="running",note="end line: gs15 /SSD/actquant_rloop/E-0105/jobs_gs15.jsonl (pulled to results/logs/)")))' "$RID" "$(date -Is)" "$G" "$CMD" "$REV" "$LOG" >> $X/jobs.jsonl
       echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $PID, \"host\": \"gs15\"}" >> $X/jobs.jsonl; echo "$RID pid $PID";;
  pull) mkdir -p $X/results/logs /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0105/gs15
        rsync -a -e "$RS" gs02-gs15:$G15/smoke/ $X/results/smoke/raw/ 2>/dev/null; rsync -a -e "$RS" gs02-gs15:$G15/raw/ /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0105/gs15/raw/
        rsync -a -e "$RS" gs02-gs15:$G15/logs/ $X/results/logs/
        rsync -a -e "$RS" gs02-gs15:$G15/jobs_gs15.jsonl $X/results/logs/ 2>/dev/null;;
  *) echo "push | run RID GPU CMD | pull";;
esac
