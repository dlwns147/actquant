#!/bin/bash
# run173.sh s173 | g173_SEED: step 173, the loss grid of 2611.38968 (its released code hybridquant @5032cac, scripts/run_grid.py, not edited) on OUR width menu: KV 16 (reference), 4, 3, 2 x state 16 (reference), 8, 6, 4, 3, 2,
# one width for each whole memory, their quantizer, no error feedback (its 25 MB fit none of our caps); WikiText-2 test, 256 + 256 tokens, 20 windows a seed, seeds 0 to 2, on our W4 weights
set -u; A=/SSD/actquant_rloop; HQ=$A/E-0054/hybridquant; O=$A/E-0194/b; mkdir -p $O; nvidia-smi -L | head -1; cd $HQ || exit 2
export PYTHONPATH=$HQ/src HF_DATASETS_CACHE=$A/E-0191/hfds HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
M="--model $A/models/q35_4b_w4awqclipstd_bf16 --kv-bits 16 4 3 2 --state-bits 16 8 6 4 3 2 --state-ef 0 --prefill 256 --dataset wikitext2 --step 1"; rc=0
for j in "$@"; do case $j in
 s173) rm -f $O/s173.jsonl; python -u scripts/run_grid.py $M --kv-bits 16 2 --state-bits 16 8 2 --decode 16 --n-docs 2 --batch-size 2 --seeds 0 --out $O/s173.jsonl || rc=1;;
 g173_[0-2]) python -u scripts/run_grid.py $M --decode 256 --n-docs 20 --batch-size 20 --seeds ${j#g173_} --out $O/$j.jsonl || rc=1;;
 *) echo "$j unknown"; rc=3;; esac; [ $rc = 0 ] && echo "$j ok" || echo "$j FAIL"; done; exit $rc
