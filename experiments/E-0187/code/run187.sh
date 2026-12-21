#!/bin/bash
# run187.sh TAG GPU [PLAN] : one br187 job in the container on GPU G (refuses a GPU showing >= 100 MiB unless Slurm). MF = rows (+1 if spec spare).
TAG=$1; G=$2; PLAN=${3:-HX1017}; P=/SSD/actquant_rloop/E-0187; cd $P; mkdir -p logs out
if [ -z "$SLURM_JOB_ID" ]; then u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ] || { echo "GPU $G busy ($u MiB)"; exit 3; }; fi
SPEC=specs/$TAG.json
MFX=$(python3 -c "import json;s=json.load(open('$SPEC'));print(len(s['rows'])+(1 if s.get('spare') else 0))")
source code/env187.sh
if [ "$PLAN" = "HX1017" ]; then export E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt; else export E168_PLAN=$P/plans/$PLAN.pt; fi
export TRITON_CACHE_DIR=$P/triton_$TAG CUDA_VISIBLE_DEVICES=$G E93_MF=$MFX
s=$(date +%s); echo "{\"tag\": \"$TAG\", \"event\": \"started\", \"t\": $s, \"gpu\": \"$G\", \"host\": \"$(hostname)\", \"plan\": \"$PLAN\"}" >> jobs_remote.jsonl
python -u code/br187.py --spec $SPEC --out out/$TAG.jsonl --no-graph > logs/$TAG.log 2>&1
rc=$?; e=$(date +%s); echo "{\"tag\": \"$TAG\", \"event\": \"end\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"gpu\": \"$G\"}" >> jobs_remote.jsonl
rm -rf $P/triton_$TAG; exit $rc
