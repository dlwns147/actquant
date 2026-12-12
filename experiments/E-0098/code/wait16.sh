#!/bin/bash
# exec_16 queue (inside aqrl_main): wait until GPU <gpu> has no process and < 1 GiB, then run job16.sh for each "<rid>|<cmd>" in turn
# (each waits for the previous to end and the GPU to be free again). usage: nohup bash wait16.sh <gpu> "<rid>|<cmd>" ... &
G=$1; shift; C=/SSD/actquant_rloop/work/e98t_code/code
free() { ! nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $G)" && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)" -lt 1024 ]; }
for x in "$@"; do
  RID=${x%%|*}; CMD=${x#*|}
  until free; do sleep 60; done
  out=$(bash $C/job16.sh $RID $G "$CMD"); echo "$(date -Is) $out"; pid=${out##* }
  while kill -0 $pid 2>/dev/null; do sleep 60; done; sleep 30
done
