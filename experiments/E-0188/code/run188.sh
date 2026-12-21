#!/bin/bash
# run188.sh TAG GPU SPEC MF : one br188 job in container aqrl_e188 on GPU (refuses a GPU showing >= 100 MiB). Outputs out/TAG.jsonl (+ .info.json,
# .cal.json), log logs/TAG.log; start/end events in jobs_remote.jsonl.   run188.sh cmd TAG GPU "python ..." : any command in the same env.
P=/SSD/actquant_rloop/E-0188; cd $P; mkdir -p logs out cal
if [ "$1" = cmd ]; then TAG=$2; G=$3; CMD=$4; else TAG=$1; G=$2; SPEC=$3; MFX=$4; CMD="python -u code/br188.py --spec $SPEC --out out/$TAG.jsonl --no-graph"; fi
u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ] || { echo "GPU $G busy ($u MiB)"; exit 3; }
s=$(date +%s); echo "{\"run_id\": \"E-0188-$TAG\", \"event\": \"started\", \"t\": $s, \"gpu\": \"$G\", \"host\": \"$(hostname)\"}" >> jobs_remote.jsonl
cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd $P && source code/env188.sh
export TRITON_CACHE_DIR=$P/triton_$TAG CUDA_VISIBLE_DEVICES=$G E93_MF=${MFX:-1}
bash -c "$CMD" > logs/$TAG.log 2>&1
rc=$?; e=$(date +%s); echo "{\"run_id\": \"E-0188-$TAG\", \"event\": \"end\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"gpu\": \"$G\"}" >> jobs_remote.jsonl
rm -rf $P/triton_$TAG; exit $rc
