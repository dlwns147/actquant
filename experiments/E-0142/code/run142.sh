#!/bin/bash
# usage: run142.sh <gpu> <tag> <arm> [run142 args...]  (env as E-0128 p52acc.sh MODE J). Refuses a GPU with a compute process (no co-location).
G=$1; TAG=$2; ARM=$3; shift 3; R=/SSD/actquant_rloop/E-0128; O=/SSD/actquant_rloop/E-0142; C=$(cd $(dirname $0); pwd)
case $G in 1|7) ;; *) echo "GPU $G not allowed"; exit 3;; esac
UUID=$(nvidia-smi -i $G --query-gpu=uuid --format=csv,noheader)
nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$UUID" && { echo "GPU $G busy"; exit 3; }
export CUDA_VISIBLE_DEVICES=$G
source $R/code125/env128a.sh; export PYTHONPATH=$C:$R/code52:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton142_$G
export E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 E132_LS=0
cd /SSD/actquant_rloop/E-0132 && python -u $C/run142.py --arm $ARM --tag $TAG --out $O/out "$@" > $O/logs/$TAG.log 2>&1
rc=$?; echo "$TAG rc=$rc"; exit $rc
