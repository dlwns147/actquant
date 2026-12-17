#!/bin/bash
# E-0140 job: run140.sh <run_id> <gpu> <mode> <util> <cells> -- <harness args...>   (mode: off|capture|retain|fd; cwd of python = E-0128 assets, read only)
RID=$1; G=$2; MODE=$3; UTIL=$4; CELLS=$5; shift 6
X=/SSD/actquant_rloop/E-0140; C=/SSD/actquant_rloop/work/rloop/experiments/E-0140/code; Y=/SSD/actquant_rloop/E-0128
source $Y/code/env128g.sh; cd $Y || exit 1
export CUDA_VISIBLE_DEVICES=$G P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee E125_SYNC=1 HK140_MODE=$MODE HK140_OUT=$X/out/$RID.npz TRITON_CACHE_DIR=/tmp/triton140_$G
export PYTHONPATH=$C:$Y/code76:$Y/code72:$Y/code69:$PYTHONPATH; unset P68_NOKV
echo "START $(date +%s) GPUS=$G"
python -u $C/h140.py --model /SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16 --strides 16 --util $UTIL --kvtok 500000 --cells "$CELLS" "$@"; rc=$?
echo "EXIT $rc $(date +%s)"
