#!/bin/bash
# PI 12-12 23:3x (user: long-input / long-output suite takes too long): stage 1 of E-0106 = 5 arms (A0 K4 K2 S5 K2S5; K3 deferred),
# long output lcb / zebra / lp on H200 (every arm of those cells on H200 / H200-ZT, D-083/D-085), long input ruler / he32 / lbv2 on
# RTXPro6000. HELMET 16K / 64K and K3 = stage 2, only for cells where stage 1 separates the arms.
#   bash code/stage1_106.sh list > results/queue106_s1.txt ;  nohup bash code/stage1_106.sh drive results/queue106_s1.txt > results/logs/E-0106-drive-s1.log 2>&1 &
set -u
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0106
case $1 in
  list) bash $X/code/launch106.sh list | grep -E '^E-0106-p-(lcb|zebra|lp|ruler|he32|lbv2)-(A0|K4|K2|S5|K2S5)\|' | \
          awk -F'|' '{split($1,a,"-"); g=a[4]; pool=(g=="lcb"||g=="zebra"||g=="lp")?"h200":"rtx"; print $1"|"pool"|"$2}' | \
          awk -F'|' 'BEGIN{n=0} {if($2=="h200"){n++; if(n%2==0)$2="h200zt"} print $1"|"$2"|"$3}' OFS='|';;
  drive) Q=$2; echo "drive start $(date -Is) pid $$"
    while IFS='|' read -r RID POOL CMD; do
      [ -z "$RID" ] && continue
      [ -e $X/results/logs/$RID.log ] && { echo "skip $RID"; continue; }
      case $RID in *-ruler-*|*-he32-*|*-lbv2-*) until [ -e $X/results/logs/E-0106-smoke2-li.log ] && grep -q '^EXIT 0' $X/results/logs/E-0106-smoke2-li.log; do
            grep -q '^EXIT [1-9]' $X/results/logs/E-0106-smoke2-li.log 2>/dev/null && { echo "smoke2-li failed: long-input lines not launched"; exit 1; }; sleep 120; done;; esac
      while [ "$(squeue -h -u $USER -o %j | grep -c '^aqrl_E-0106-')" -ge 16 ]; do sleep 120; done
      T=3-00:00:00; [ $POOL = rtx ] || T=1-00:00:00; bash $X/code/sjob.sh "$RID" $POOL "$CMD" --time=$T
    done < $Q; echo "drive end $(date -Is)";;
esac
