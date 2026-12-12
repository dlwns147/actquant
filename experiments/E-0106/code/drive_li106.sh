#!/bin/bash
# PI 12-12 23:3x (user: spend the GPU time on long-input benchmarks): long-input lines of the queue (ruler / he16 / he32 / lbv2) go to a free
# gs15 GPU first (job106g.sh in aqrl_main), else Slurm RTXPro6000 (<= 8 E-0106 rtx jobs). Same GPU type either way (RTX PRO 6000 Blackwell).
#   bash code/drive_li106.sh <queue>
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0106; J=$X/jobs.jsonl; Q=$1
SSH="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=auto -o ControlPath=$X/results/cm106 -o ControlPersist=15m gs02-gs15"
grep -E '^E-0106-q-(ruler|he16|he32|lbv2)-' $Q | while IFS='|' read -r RID POOL CMD; do
  [ -e $X/results/logs/$RID.log ] && { echo "skip $RID"; continue; }
  while true; do
    free=$($SSH "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits" 2>/dev/null | awk -F', ' '$2 < 1024 {print $1}' | head -1)
    if [ -n "$free" ]; then
      ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 "docker exec -i aqrl_main tar -C /SSD/actquant_rloop/work/rloop/experiments -xf -" < <(tar -C $X/.. -cf - --exclude __pycache__ E-0106/code)
      out=$($SSH "docker exec aqrl_main bash /SSD/actquant_rloop/work/rloop/experiments/E-0106/code/job106g.sh $RID $free '$CMD'")
      pid=$(echo "$out" | awk -v r=$RID '$1==r {print $2}')
      if [ -n "$pid" ]; then
        python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0106",event="launch",launched=a[2],where="gs15:aqrl_main",host="gs15",gpus=1,gpu_ids=a[3],gpu_type="RTXPro6000",log="gs15:/SSD/actquant_rloop/work/rloop/experiments/E-0106/results/logs/"+a[1]+".log",cmd=a[4],status="running",note="end line in gs15 E-0106/jobs_gs15.jsonl")))' "$RID" "$(date -Is)" "$free" "$CMD" >> $J
        echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $pid, \"host\": \"gs15\"}" >> $J
        echo "gs15 placeholder: real log on gs15" > $X/results/logs/$RID.log; echo "$(date -Is) gs15 GPU $free -> $RID pid $pid"; sleep 60; break
      fi
      echo "$(date -Is) gs15 start failed: $out"
    fi
    if [ "$(squeue -h -u $USER -p RTXPro6000 -o %j | grep -c '^aqrl_E-0106-')" -lt 8 ]; then
      bash $X/code/sjob.sh "$RID" rtx "$CMD" --time=3-00:00:00; echo "$(date -Is) rtx -> $RID"; break; fi
    sleep 120
  done
done
echo "drive_li end $(date -Is)"
