#!/bin/bash
# gs15-nas probe for scripts/watch.py (D-049): every local GPU that is free (no compute process, < 1 GB used)
# is an idle lane ("idle gpu<N>"; watch.py wakes after idle_min); /SSD over 97% -> stall.
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null | while IFS=', ' read -r i m; do
  [ "${m:-0}" -lt 1000 ] && echo "idle gpu$i (free: ${m} MiB used)"
  [ "${m:-0}" -ge 1000 ] && echo "busy gpu$i"
done
p=$(df --output=pcent /SSD 2>/dev/null | tail -1 | tr -dc 0-9)
[ -n "$p" ] && [ "$p" -gt 97 ] && echo "stall gs15 /SSD ${p}% used (over 97%): clean closed experiments"
exit 0
