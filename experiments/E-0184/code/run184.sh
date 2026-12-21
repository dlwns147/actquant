#!/bin/bash
# run184.sh TAG GPU SPEC MF [extra env assignments...] : one br184 job on one gs15 GPU (detached via docker exec -d); pid in logs/TAG.pid, events in jobs_remote.jsonl
TAG=$1; G=$2; SPEC=$3; MFX=$4; shift 4; P=/SSD/actquant_rloop/E-0184; cd $P
echo $$ > logs/$TAG.pid
s=$(date +%s); echo "{\"run_id\": \"E-0184-$TAG\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> jobs_remote.jsonl
source code/${ENVF:-env184.sh}
for kv in "$@"; do export "$kv"; done
export TRITON_CACHE_DIR=$P/triton_$TAG CUDA_VISIBLE_DEVICES=$G E93_MF=$MFX
python -u code/${BR:-br184}.py --spec $SPEC --out out/$TAG.jsonl > logs/$TAG.log 2>&1
rc=$?; e=$(date +%s); echo "{\"run_id\": \"E-0184-$TAG\", \"event\": \"end\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"gpu\": $G}" >> jobs_remote.jsonl
rm -rf $P/triton_$TAG
