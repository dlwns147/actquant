#!/bin/bash
# login node: wait (<= 9 min per call) until both replay jobs of round r exit 0, pull their stat files, screen. usage: collect157.sh <r> [logname suffix for ab cd, default r<r>ab r<r>cd]
r=$1; LAB=${2:-r${r}ab}; LCD=${3:-r${r}cd}; SSH="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15"; cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0157
for i in $(seq 1 26); do
  o=$($SSH "docker exec aqrl_main bash -c 'cd /SSD/actquant_rloop/E-0157/logs; grep -ac \"^EXIT 0\" $LAB.log $LCD.log; grep -ac \"^EXIT [1-9]\" $LAB.log $LCD.log'" | tr '\n' ' ')
  case "$o" in *"$LAB.log:1 $LCD.log:1"*) break;; esac; case "$o" in *"log:1 "*"log:1 "*"log:1"*) ;; esac
  python3 -c "import time;time.sleep(20)"
done
echo "status: $o"
for x in $LAB:r${r}ab $LCD:r${r}cd; do d=${x#*:}; $SSH "docker exec aqrl_main tar cf - -C /SSD/actquant_rloop/E-0157/out/$d ." | tar xf - -C results/data; done
for k in a b c d; do [ -e results/data/stat_${k}_r$r.npz ] && python3 code/screen157.py results/data ${k}_r$r results/plans/${k}_r$r.npy results/data/screen_${k}_r$r.json | head -4; done
