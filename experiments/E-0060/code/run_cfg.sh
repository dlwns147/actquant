#!/bin/bash
# run_cfg.sh <cfg name> <out dir> <m> : one configuration through code/score60.py (= unchanged tests/rloop/e0013_score2.py, --w_method awq
# --seed 0 as E-0022 p1) on the rebuilt panel (E-0022 configs: panel_e22, 4 tasks; fp16: panel_fp16 = HELMET-200 rows 0..49, 2 ICL tasks).
# cwd = the tf5 tree (job.sh does the cd).
set -eu
E=/SSD/actquant_rloop/work/rloop/experiments/E-0060; A=/SSD/actquant_rloop/E-0060; C=$1; O=$2; M=$3
if [ "$C" = fp16 ]; then P=$A/panel_fp16.jsonl; T="icl_banking77 icl_clinic150"; else P=$A/panel_e22.jsonl; T="json_kv kilt_hotpotqa kilt_nq icl_banking77"; fi
# panel_fp16 ranks are the HELMET-200 row ids i (0..49): rank < M selects the first M rows
mkdir -p $O
python3 -u $E/code/score60.py --w_method awq --seed 0 --cfgs $E/results/inputs/cfgs_$C.json --panel $P --m $M --tasks $T --out $O
