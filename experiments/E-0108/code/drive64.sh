#!/bin/bash
# exec_5: HELMET 64K, 7 arms, one GPU each on free gs15 GPUs (< 1 GiB used, not GPU 3); waits for a free GPU, sleeps 120 s after each launch (exec_2 raced).
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0108; cd $X
SSH="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
for a in S5-b K3S5 K2S5 A0 R; do
  RID=E-0108-he64-$a; [ $a = A0 -o $a = R ] && RID=$RID-b; A=${a%-b}; CMD="python \$E108C/run108.py --bench helmet --lens 64k --arm $A --out \$X108/he_prod"
  while true; do
    free=$($SSH "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits" | awk -F', ' '$1!=3 && $2 < 1024 {print $1}' | head -1)
    if [ -n "$free" ]; then sleep 20; $SSH "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits" | awk -F', ' -v g=$free '$1==g && $2 < 1024' | grep -q . || continue;  out=$(bash code/x108.sh run $RID $free "$CMD" < /dev/null 2>&1); echo "$(date -Is) GPU $free -> $RID: $out" | cut -c1-200; sleep 240; break; fi
    sleep 60
  done
done
echo "all launched $(date -Is)"
