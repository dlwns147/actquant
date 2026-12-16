#!/bin/bash
# E-0128 p49: wait for GPU $1 (KV pid $3 for GPUs 4/7, or p48 accuracy job ended) then run the state-cell list p49/st_$1.txt. usage: p49w.sh <gpu> <list> [pid] [decoy arg so that p50run.sh sees "p49u.sh <gpu> " in ps]
G=$1; LF=$2; PID=$3; cd /SSD/actquant_rloop/E-0128 || exit 1
[ -n "$PID" ] && while kill -0 $PID 2>/dev/null; do sleep 30; done
free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] && ! ps aux | grep -v grep | grep -q "p12acc.sh $G "; }
while :; do if free; then sleep 25; free && break; fi; sleep 45; done
bash code/p49u.sh $G $LF 6
