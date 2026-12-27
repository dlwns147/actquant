#!/bin/bash
# q9_export.sh (step 155, part A; inside the tf5 container, cwd E-0098 after env.sh): 4-layer smoke (/tmp), the 9B W4 build + checks, then the same held-out loss for the 4B and its W4 build (context)
set -u; A=/SSD/actquant_rloop; Q=$A/E-0194/q9; H=/SSD/huggingface/Qwen; S=$A/work/rloop/experiments/E-0194/code/q9_export.py; mkdir -p $Q/logs
W=/SSD/huggingface/datasets/wikitext/wikitext-2-raw-v1/0.0.0/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-test.arrow
P=$(ls -d /SSD/hf_datasets/mit-han-lab___pile-val-backup/default*/0.0.0/*/ | head -1)
run() { n=$1; shift; python -u $S --wikitext $W "$@" > $Q/logs/$n.log 2>&1 || { tail -n 25 $Q/logs/$n.log | cut -c1-500; echo "$n FAILED"; exit 1; }; grep "WIKILOSS\|CHECK\|clip counts" $Q/logs/$n.log | cut -c1-300; echo "$n ok"; }
C="--bits 4 --group 128 --clip std --model $H/Qwen3.5-9B --pileval $P"
run smoke $C --out /tmp/q9smoke --layers 4
run export $C --out $Q
run loss4b_fp --loss_only $H/Qwen3.5-4B
run loss4b_w4 --loss_only $A/models/q35_4b_w4awqclipstd_bf16
