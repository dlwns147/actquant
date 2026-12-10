#!/bin/bash
# waitgpu.sh <ngpu> : prints the ids of <ngpu> EMPTY GPUs (no compute process and < 1 GiB used, both checks twice 20 s apart), waiting (sleep 300) until found.
N=${1:-1}
while true; do
  a=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  free=""
  for g in $(nvidia-smi --query-gpu=index --format=csv,noheader); do
    u=$(nvidia-smi -i $g --query-gpu=uuid --format=csv,noheader); m=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
    echo "$a" | grep -q "$u" && continue; [ "$m" -lt 1024 ] && free="$free $g"
  done
  sleep 20
  # (second check after 20 s; a third one in the job lock holder is the memory-visible wait in job95.sh)
  ok=""
  for g in $free; do
    u=$(nvidia-smi -i $g --query-gpu=uuid --format=csv,noheader); m=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
    nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" && continue; [ "$m" -lt 1024 ] && ok="$ok $g"
  done
  set -- $ok
  if [ $# -ge $N ]; then echo "${@:1:$N}" | tr ' ' ','; exit 0; fi
  sleep 300
done
