#!/bin/bash
# poll until N end lines (or a failed one) in jobs_remote.jsonl; max ~9 min per invocation
N=${1:-23}
for i in $(seq 1 54); do
  r=$(ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 'docker exec aqrl_main bash -lc "grep -c \"\\\"end\\\"\" /SSD/actquant_rloop/E-0183/jobs_remote.jsonl; grep -c failed /SSD/actquant_rloop/E-0183/jobs_remote.jsonl"' 2>/dev/null | tr '\n' ' ')
  echo "$(date -u +%H:%M) $r"; set -- $r; [ "${2:-0}" != "0" ] && { echo FAILED; exit 2; }; [ "${1:-0}" -ge "$N" ] && { echo ALLDONE; exit 0; }; sleep 10
done
