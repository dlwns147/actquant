#!/bin/bash
# exec_14 queue driver (start with: source scripts/kit.sh; bg E-0098 drive14 <hours> bash experiments/E-0098/code/drive14.sh).
# exec_14 v4: run ids E-0100-j2-<ARM>-<SET> (E-0100-j-* were cancelled while pending, before the ring-kernel rework).
# Launches the 27 E-0100 engine98j jobs in order (short200, e90, new200; arms R K K2 S5 Sb K3S5 K2S5 K3Sb K2Sb): a gs15 GPU with no
# process and < 1 GiB first (one ssh connection, ControlMaster), else Slurm RTXPro6000 while fewer than 8 of our aqrl_E-0100-j-* jobs are
# queued or running. A failed gs15 start (GPU taken meanwhile) leaves a launch + failed end line; that job is then submitted to Slurm
# under run id <rid>-s. Exits when every job is launched. Polls every 5 min.
E98=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0098; cd $E98
CP=$E98/results/tmp/cm14; mkdir -p $E98/results/tmp
export SSHOPT="-o ControlMaster=auto -o ControlPath=$CP -o ControlPersist=15m"
SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf $SSHOPT gs02-gs15"
todo=(); for s in short200 e90 new200; do for a in R K K2 S5 Sb K3S5 K2S5 K3Sb K2Sb; do todo+=("$a:$s"); done; done
J=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0100/jobs.jsonl
i=0
while [ $i -lt ${#todo[@]} ]; do
  IFS=: read -r a s <<< "${todo[$i]}"; rid=E-0100-${JV:-j2}-$a-$s
  if grep -q "\"run_id\": \"$rid\", \"event\": \"submitted\"" $J; then i=$((i+1)); continue; fi
  free=$($SSH "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits" 2>/dev/null | awk -F', ' '$2 < 1024 {print $1}' | head -1)
  if [ -n "$free" ]; then
    echo "$(date -Is) gs15 GPU $free -> $rid"
    if bash code/launch14.sh gs15 $a $s $free; then i=$((i+1)); sleep 120; continue; fi
    # the failed attempt left a launch + failed end line under $rid: the Slurm retry uses run id <rid>-s
  fi
  n=$(squeue -h -u $USER -o %j | grep -c "^aqrl_E-0100-${JV:-j2}-" || true)
  if [ "$n" -lt 8 ]; then
    if grep -q "\"run_id\": \"$rid\", \"exp\"" $J; then
      echo "$(date -Is) slurm (retry id) -> $rid"; sed "s/^RID=E-0100-\${JV:-j2}-\$arm-\$set_;/RID=E-0100-\${JV:-j2}-\$arm-\$set_-s;/" code/launch14.sh > results/tmp/launch14s.sh
      bash results/tmp/launch14s.sh slurm $a $s && i=$((i+1))
    else
      echo "$(date -Is) slurm -> $rid"; bash code/launch14.sh slurm $a $s && i=$((i+1))
    fi
    continue
  fi
  sleep 300
done
echo "all ${#todo[@]} launched $(date -Is)"
$SSH -O exit 2>/dev/null; rm -f $E98/results/tmp/launch14s.sh
