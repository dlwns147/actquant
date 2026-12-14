#!/bin/bash
# wait until gs15 GPU $1 is free (< 1 GiB), then x118.sh run $2 $1 "$3"   (one ssh per 30 s poll, origin.conf ControlMaster)
SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
until [ "$($SSH "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1")" -lt 1024 ]; do sleep 30; done
sleep 20; bash /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0118/code/x118.sh run "$2" "$1" "$3"
