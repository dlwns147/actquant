#!/bin/bash
# run188s2.sh TAG GPU : one step-2 br188s2 job (specs/TAG.json) in container aqrl_e188 on GPU G (refuses a GPU showing >= 100 MiB). The
# plan comes from the spec: HX1017 -> /SSD/actquant_rloop/E-0183/plans/HX1017.pt, else /SSD/actquant_rloop/E-0188/plans/<plan>.pt
# (written by mkplan188s2.py); E93_MF = rows. Outputs out/TAG.jsonl (+ .info.json with the runtime allocation, + .lp_<rid>.pt), log logs/TAG.log.
P=/SSD/actquant_rloop/E-0188; cd $P; mkdir -p logs out
TAG=$1; G=$2
u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ] || { echo "GPU $G busy ($u MiB)"; exit 3; }
PLAN=$(python3 -c "import json;print(json.load(open('specs/$TAG.json'))['plan'])"); MFX=$(python3 -c "import json;print(len(json.load(open('specs/$TAG.json'))['rows']))")
if [ "$PLAN" = HX1017 ]; then PF=/SSD/actquant_rloop/E-0183/plans/HX1017.pt; else PF=$P/plans/$PLAN.pt; fi
[ -f "$PF" ] || { echo "plan file $PF missing"; exit 4; }
s=$(date +%s); echo "{\"run_id\": \"E-0188-$TAG\", \"event\": \"started\", \"t\": $s, \"gpu\": \"$G\", \"host\": \"$(hostname)\", \"plan\": \"$PF\"}" >> jobs_remote.jsonl
cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd $P && export E168_PLAN=$PF && source code/env188.sh
export TRITON_CACHE_DIR=$P/triton_$TAG CUDA_VISIBLE_DEVICES=$G E93_MF=$MFX
python -u code/br188s2.py --spec specs/$TAG.json --out out/$TAG.jsonl --no-graph > logs/$TAG.log 2>&1
rc=$?; e=$(date +%s); echo "{\"run_id\": \"E-0188-$TAG\", \"event\": \"end\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"gpu\": \"$G\"}" >> jobs_remote.jsonl
rm -rf $P/triton_$TAG; exit $rc
