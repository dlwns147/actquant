#!/bin/bash
# run137b.sh smoke137b*|all137b*: step 137 (b), probe137b.py on one GPU -> E-0194/b/NAME.jsonl.npz (the name gs14b.sh brings back), log E-0191/logs/NAME.log. smoke = 1 scene per gap (4 texts); all = 128 texts.
# PASS / FAIL lines: unchanged model; deployed Triton kernels against the state write used here (both plans, real inputs of layer 17). A repeat needs a new name. BT = codec rows x tokens in a batch (default 72,000, at most 32 texts)
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; O=$A/E-0194/b; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || { echo "env187.sh is not loaded"; exit 2; }; mkdir -p $O logs; rc=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_137b_${CUDA_VISIBLE_DEVICES:-0}
for f in E-0183/plans/HX1017.pt E-0189/plans/DB7.pt E-0191/out/coef/{P75_const,P103_HX1017_cmp,P103_DB7_cmp}.npz E-0190/out/basis_all/rsr_table_all.npz E-0194/texts136.json; do [ -f $A/$f ] || { echo "missing $f"; exit 4; }; done
for j in "$@"; do case $j in smoke137b*) n=1;; all137b*) n=1000;; *) echo "unknown $j"; exit 3;; esac; L=logs/$j.log
 python -u $C/probe137b.py run $O/$j.jsonl.npz $n > $L 2>&1 && { grep "PASS\|FAIL" $L | cut -c1-420; grep "^batch\|^ok" $L | tail -n 5 | cut -c1-420; echo "$j ok"; } || { grep "PASS\|FAIL" $L | cut -c1-420; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; rc=1; }; done; exit $rc
