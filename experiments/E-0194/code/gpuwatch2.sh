#!/bin/bash
# gpuwatch2.sh [CARDS]: gpuwatch.sh, cards named (e.g. "0 2 3 6", work that waits on the host by design and leaves no room for another run) are told only when EMPTY. As before: looks at gs14 every 4 min (10 readings, 2 s apart) and ENDS with a line when a card has been empty in two looks in a row, or a card of ours has done < 50 % in four looks in a row (user 12-31 06:18: they should not have to check). The session that started it is woken by its end, acts, and starts it again. Every look goes to gpuwatch.log
SK="$*"; F=/login2-data/leesangjun/.ssh/origin.conf; L=$(dirname $0)/gpuwatch.log; declare -A e l
while :; do
 o=$(ssh -n -F $F gs02-gs14 'for i in 1 2 3 4 5 6 7 8 9 10; do nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits; sleep 2; done' 2>/dev/null | awk -F, 'NF==3{u[$1]+=$2;m[$1]=$3;n[$1]++}END{for(i in u)printf "%d %.0f %d\n",i,u[i]/n[i],m[i]}' | sort -n)
 [ -n "$o" ] && { echo "$(date '+%m-%d %H:%M') $(echo "$o" | awk '{printf "%s:%s%%/%dGB ",$1,$2,$3/1024}')" >> $L; r=
 while read i u m; do
  if [ $m -lt 1000 ]; then e[$i]=$((${e[$i]:-0}+1)); l[$i]=0; else e[$i]=0; if [ $u -lt 50 ]; then l[$i]=$((${l[$i]:-0}+1)); else l[$i]=0; fi; fi
  [ ${e[$i]} -ge 2 ] && r="$r card $i empty;"; [ ${l[$i]} -ge 4 ] && [[ " $SK " != *" $i "* ]] && r="$r card $i at $u % for 16 min;"
 done <<< "$o"; [ -n "$r" ] && { echo "GPU WATCH gs14 $(date '+%m-%d %H:%M'):$r"; tail -n 2 $L; exit 0; }; }
 sleep 220
done
