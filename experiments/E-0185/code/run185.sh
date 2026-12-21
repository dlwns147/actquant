#!/bin/bash
# run185.sh TAG GPU SPEC MF [br185 args...] : one br185 job in the container on GPU (gs15: refuses a GPU showing >= 100 MiB; Slurm: GPU 0 of the job).
# Outputs out/TAG.jsonl (+ .info.json, .probe.npz), log logs/TAG.log; start/end events in jobs_remote.jsonl.
TAG=$1; G=$2; SPEC=$3; MFX=$4; shift 4; P=/SSD/actquant_rloop/E-0185; cd $P; mkdir -p logs out
if [ -z "$SLURM_JOB_ID" ]; then u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ] || { echo "GPU $G busy ($u MiB)"; exit 3; }; fi
s=$(date +%s); echo "{\"run_id\": \"E-0185-$TAG\", \"event\": \"started\", \"t\": $s, \"gpu\": \"$G\", \"host\": \"$(hostname)\"}" >> jobs_remote.jsonl
source code/env185.sh
export TRITON_CACHE_DIR=$P/triton_$TAG CUDA_VISIBLE_DEVICES=$G E93_MF=$MFX
echo $$ > logs/$TAG.pid
python -u code/br185.py --spec $SPEC --out out/$TAG.jsonl "$@" > logs/$TAG.log 2>&1
rc=$?; e=$(date +%s); echo "{\"run_id\": \"E-0185-$TAG\", \"event\": \"end\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"gpu\": \"$G\"}" >> jobs_remote.jsonl
rm -rf $P/triton_$TAG; exit $rc
