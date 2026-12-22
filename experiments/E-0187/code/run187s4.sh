#!/bin/bash
# run187s4.sh TAG GPU [MAXSTEPS] : one step-4 forced-scoring job (br187s4, spec specs/TAG.json) in the container (cwd /SSD/actquant_rloop/E-0187);
# gs14: refuses a GPU showing >= 100 MiB (Slurm: GPU of the job). Outputs out/s4/TAG.jsonl (+ .npz, .info.json), log logs/s4_TAG.log;
# MAXSTEPS > 0 = timing / memory probe: outputs out/s4/TAG_probeN.* (never read by ana187s4), log logs/s4_TAG_probeN.log.
TAG=$1; G=$2; MS=${3:-0}; P=/SSD/actquant_rloop/E-0187; cd $P; mkdir -p logs out/s4
OT=$TAG; [ "$MS" != 0 ] && OT=${TAG}_probe$MS
if [ -z "$SLURM_JOB_ID" ]; then u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ] || { echo "GPU $G busy ($u MiB)"; exit 3; }; fi
MFX=$(python3 -c "import json;print(len(json.load(open('specs/$TAG.json'))['rows']))")
source code/env187.sh
export E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt TRITON_CACHE_DIR=$P/triton_s4_$TAG E93_MF=$MFX
[ -z "$SLURM_JOB_ID" ] && export CUDA_VISIBLE_DEVICES=$G
s=$(date +%s); echo "{\"tag\": \"s4_$OT\", \"event\": \"started\", \"t\": $s, \"gpu\": \"$G\", \"host\": \"$(hostname)\"}" >> jobs_remote.jsonl
python -u code/br187s4.py --spec specs/$TAG.json --out out/s4/$OT.jsonl --max-steps $MS > logs/s4_$OT.log 2>&1
rc=$?; e=$(date +%s); echo "{\"tag\": \"s4_$OT\", \"event\": \"end\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"gpu\": \"$G\"}" >> jobs_remote.jsonl
rm -rf $P/triton_s4_$TAG; exit $rc
