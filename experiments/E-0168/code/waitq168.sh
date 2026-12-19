#!/bin/bash
# waitq168.sh GPU QUEUE : start queue168.sh on GPU only once the GPU is free (< 100 MiB, 3 checks 20 s apart), so no shard is claimed while another user's process holds it.
G=$1; Q=$2; X=/SSD/actquant_rloop/E-0168; n=0
while [ $n -lt 3 ]; do [ -e $X/STOP ] && exit 0
  u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "$u" -lt 100 ]; then n=$((n+1)); else n=0; fi; sleep 20; done
exec /bin/bash $X/code/queue168.sh $G $Q
