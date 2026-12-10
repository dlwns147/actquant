#!/bin/bash
# job95.sh <run_id> <ngpu> "<cmd>": detached lane. launch line (gpu_ids "wait") -> waits for <ngpu> EMPTY GPUs (waitgpu.sh) -> gpu event line
# -> runs cmd with START / EXIT stamps -> end line. The caller (lane.sh) appends the "submitted" line with the pid.
X=/SSD/actquant_rloop/work/rloop/experiments/E-0095; J=$X/jobs.jsonl; cd $X || exit 1
RID=$1; N=$2; CMD=$3; LOG=results/logs/$RID.log; mkdir -p results/logs
REV=$(find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum | cut -c1-16)
python3 -c 'import json,sys; v=sys.argv; print(json.dumps(dict(run_id=v[1],exp="E-0095",event="launch",launched=v[2],where="local:gpu(wait for empty)",host=v[6],gpus=int(v[3]),gpu_ids="wait",gpu_type="RTXPro6000",log="experiments/E-0095/"+v[4],cmd=v[7],code_rev=v[5],status="running")))' "$RID" "$(date -Is)" "$N" "$LOG" "$REV" "$(hostname -s)" "$CMD" >> $J
{
exec 9>$X/results/.gpulock; flock 9   # one lane at a time chooses, and keeps the lock until its process shows up in nvidia-smi
G=$(bash code/waitgpu.sh $N)
echo "{\"run_id\": \"$RID\", \"event\": \"gpu\", \"gpu_ids\": \"$G\", \"where\": \"local:gpu$G\", \"t\": $(date +%s)}" >> $J
export CUDA_VISIBLE_DEVICES=$G
s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"
source code/env.sh
bash -c "$CMD" & CP=$!
for i in $(seq 60); do sleep 10; m=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ "$m" -ge 1024 ] && break; done; flock -u 9   # lock kept until the job's memory shows on its GPU (max 10 min)
wait $CP; rc=$?
e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"$RID\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> $J
exit $rc
} > $LOG 2>&1 &
P=$!
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $P, \"host\": \"$(hostname -s)\"}" >> $J
wait $P
