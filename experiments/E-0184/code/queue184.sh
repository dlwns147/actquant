#!/bin/bash
# queue184.sh GPU QUEUE MF : worker on one gs15 GPU; waits until the GPU shows < 100 MiB (3 checks 20 s apart), claims the next job name of QUEUE (mkdir claim), runs run184.sh; STOP file ends it. pid in logs/worker_g$G.pid
G=$1; Q=$2; MFX=$3; P=/SSD/actquant_rloop/E-0184; CL=$P/claims; mkdir -p $CL; echo $$ > $P/logs/worker_g$G.pid
while true; do
  n=0; while [ $n -lt 3 ]; do [ -e $P/STOP ] && exit 0; u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); if [ "$u" -lt 100 ]; then n=$((n+1)); else n=0; fi; sleep 20; done
  T=; while read J; do [ -z "$J" ] && continue; if mkdir $CL/$J 2>/dev/null; then T=$J; break; fi; done < $Q
  [ -z "$T" ] && exit 0
  BR=${BR:-br184} bash $P/code/run184.sh $T $G specs/$T.json $MFX
done
