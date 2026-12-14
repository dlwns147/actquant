#!/bin/bash
# E-0121 p1c worker (gs15, inside aqrl_main): wk1c.sh <worker id> <gpu>. Same as wk121.sh but: fresh out root grid1c (no resume from the partial _pm files in grid/),
# lock1c/tries1c, cells from code/cells1c.txt, ROWS=auto (cell121.py), JNT-JNT@96 with MAXSEQS=96 (try 1) / 64 (try 2). One line per cell.
W=$1; G=$2; source /SSD/actquant_rloop/E-0121/code/env121g.sh; cd /SSD/actquant_rloop/E-0121 || exit 1
J=/SSD/actquant_rloop/E-0121/jobs_gs15.jsonl; mkdir -p lock1c tries1c logs grid1c
ev() { echo "{\"run_id\": \"$1\", \"exp\": \"E-0121\", \"event\": \"$2\", \"t\": $(date +%s), \"worker\": \"$W\", \"gpu\": $G, \"gpu_type\": \"RTX PRO 6000\"$3}" >> $J; }
tag() { IFS=: read kv st m <<< "$1"; [ $kv = JNT ] && echo JNT-JNT || echo $kv-$st; }
isdone() { local f=grid1c/m${1##*:}/pu_$(tag $1).jsonl; [ -f $f ] && [ "$(wc -l < $f)" = 360 ]; }
export OUTROOT=grid1c
for c in $(cat code/cells1c.txt); do
  isdone $c && continue
  n=$(cat tries1c/${c//:/_} 2>/dev/null || echo 0); [ $n -ge 2 ] && continue
  mkdir lock1c/${c//:/_} 2>/dev/null || continue
  echo $((n+1)) > tries1c/${c//:/_}; rid=c-${c//:/_}-t$((n+1)); ms=128
  case $c in JNT:*) [ $n = 0 ] && ms=96 || ms=64;; esac
  ev $rid started ", \"max_seqs\": $ms"; s=$(date +%s)
  MAXSEQS=$ms bash code/grid121.sh $c > logs/$rid.log 2>&1; rc=$?
  ev $rid end ", \"rc\": $rc, \"start\": $s, \"end\": $(date +%s), \"max_seqs\": $ms, \"rows360\": $(isdone $c && echo true || echo false)"
  rmdir lock1c/${c//:/_}
  echo "[wk1c $W] $(date +%m-%d\ %T) $c rc $rc done=$(isdone $c && echo y || echo n)"
  isdone $c || { [ $n = 0 ] && { sleep 1; exec bash code/wk1c.sh $W $G; }; }
done
echo "[wk1c $W] all cells finished $(date +%T)"
