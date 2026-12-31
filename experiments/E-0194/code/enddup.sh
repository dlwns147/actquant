#!/bin/bash
# enddup.sh RUN SPEC: when RUN (mine) reaches SPEC, which another of my runs is already doing, end RUN's copy: the YOUNGER k322n.sh of exactly that spec and its child, by PID, only if an older one lives or its result is on file
F=/login2-data/leesangjun/.ssh/origin.conf; L=$(dirname $0)/../runs/$1/log.txt; B=/SSD/actquant_rloop/e185/assets/E-0194/b/$2.jsonl.kl.npz
while ! grep -q "^EXIT" $L; do
 o=$(ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 ps -eo pid,ppid,etimes,args | grep -E 'k322n.sh $2\$' | grep -v grep; ls $B 2>/dev/null | sed 's/^/FILE /'" 2>/dev/null)
 n=$(echo "$o" | grep -c k322n.sh); f=$(echo "$o" | grep -c ^FILE)
 if [ $((n+f)) -ge 2 ] && [ $n -ge 1 ] && grep -q "^part" $L; then y=$(echo "$o" | grep k322n.sh | sort -k3n | head -n 1 | awk '{print $1}'); c=$(ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 ps -o pid= --ppid $y" 2>/dev/null | tr -d ' ')
  ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 kill $y $c" 2>/dev/null; echo "$(date +%H:%M) $1: ended its copy of $2 (pids $y $c)"; exit; fi
 sleep 15; done; echo "$1 ended before"
