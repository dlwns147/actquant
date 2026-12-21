#!/bin/bash
# run187s2.sh TAG ARM GPU : one stage-2 gen187 job (spec specs/TAG.json, arm HX|Q9) in the container; gs14: refuses a GPU showing >= 100 MiB (Slurm: GPU 0
# of the job). Outputs out/s2/ARM_TAG.jsonl (+ .info.json: allocation, phase checks, sustained tok/s), log logs/s2_ARM_TAG.log, events jobs_remote.jsonl.
TAG=$1; ARM=$2; G=$3; P=/SSD/actquant_rloop/E-0187; cd $P; mkdir -p logs out/s2
if [ "$TAG" = qtest ]; then      # kernel tests on this GPU type (p=1 bitwise + Q9 commit tests, all 24 HX1017 layers): out/qtest187_<host>.json
  source code/env187.sh; export CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=$P/triton_qtest_$(hostname -s)
  python -u code/qtest187.py out/qtest187_$(hostname -s).json --layers synth,all --orig prefix/gdn187k_prefix.py > logs/qtest187_$(hostname -s).log 2>&1; rc=$?
  rm -rf $P/triton_qtest_$(hostname -s); exit $rc
fi
if [ -z "$SLURM_JOB_ID" ]; then u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ] || { echo "GPU $G busy ($u MiB)"; exit 3; }; fi
MFX=$(python3 -c "import json;print(len(json.load(open('specs/$TAG.json'))['rows']))")
source code/env187.sh
export E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt E126_LS=0 TRITON_CACHE_DIR=$P/triton_s2_${ARM}_$TAG CUDA_VISIBLE_DEVICES=$G E93_MF=$MFX
s=$(date +%s); echo "{\"tag\": \"s2_${ARM}_$TAG\", \"event\": \"started\", \"t\": $s, \"gpu\": \"$G\", \"host\": \"$(hostname)\"}" >> jobs_remote.jsonl
python -u code/gen187.py --spec specs/$TAG.json --out out/s2/${ARM}_$TAG.jsonl --arm $ARM > logs/s2_${ARM}_$TAG.log 2>&1
rc=$?; e=$(date +%s); echo "{\"tag\": \"s2_${ARM}_$TAG\", \"event\": \"end\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"gpu\": \"$G\"}" >> jobs_remote.jsonl
rm -rf $P/triton_s2_${ARM}_$TAG; exit $rc
