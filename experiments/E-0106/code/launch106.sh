#!/bin/bash
# E-0106 production queue on engine98j (E98_KVG=128), RTXPro6000, one Slurm job per (group, arm); <= 8 E-0106 jobs in the queue at once.
#   bash code/launch106.sh list  > results/queue106.txt     (all production jobs, in launch order: long output + RULER first, then HELMET, LongBench v2)
#   nohup bash code/launch106.sh drive results/queue106.txt > results/logs/E-0106-drive.log 2>&1 &   (submits the next line whenever < 8 E-0106 jobs are queued)
# Only after E-0098 exec_14 accepted engine98j (experiments/E-0098/report.md "## exec_14").
set -u
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0106; C=/SSD/actquant_rloop/work/rloop/experiments/E-0106/code
ARMS="A0 K4 K3 K2 S5 K2S5"
case $1 in
  list)
    for G in lcb zebra lp ruler he16 he32 he64 lbv2; do
      case $G in lp) CELLS=countdown_8k,travel_8k;; ruler) CELLS=ruler;; he16|he32|he64) CELLS=$(python3 -c "import sys; sys.path.insert(0,'$X/code'); import common106 as C; print(','.join(c for c in C.GROUPS['helmet'] if c.endswith('@${G#he}k')))");; *) CELLS=$G;; esac
      for A in $ARMS; do
        case $G in lcb|zebra) MF=$([ $A = A0 ] && echo 32 || echo 128);; lp) MF=$([ $A = A0 ] && echo 64 || echo 128);; *) MF=8;; esac   # E93_MF: rows per slice (arena = MF x Tmax)
        echo "E-0106-p-$G-$A|E93_MF=$MF E98_KVG=128 python -u $C/run106.py --arm $A --cells $CELLS"; done
    done;;
  drive)
    Q=$2; echo "drive start $(date -Is) pid $$"
    while IFS='|' read -r RID CMD; do
      [ -z "$RID" ] && continue
      [ -e $X/results/logs/$RID.log ] && { echo "skip $RID (log exists)"; continue; }
      while [ "$(squeue -h -u $USER -o %j | grep -c '^aqrl_E-0106-')" -ge 8 ]; do sleep 120; done
      bash $X/code/sjob.sh "$RID" rtx "$CMD" --time=3-00:00:00
    done < $Q
    echo "drive end $(date -Is)";;
  *) echo "list | drive <queue>";;
esac
