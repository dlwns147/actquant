#!/bin/bash
# E-0038 fix round (12-07): verdict scoring of the locked pick on one task, inside the actquant docker image.
# Cause of the 12-04 failures (630ae8, de53b2, 421134, d2dca2): LlamaEvaluator loads chat:gov_report; `datasets` asked
# the interactive trust_remote_code question for launch/gov_report, armed a 15 s SIGALRM, and the alarm fired later in
# tokenization (ValueError from datasets/load.py _raise_timeout_error). Fix: HF_DATASETS_TRUST_REMOTE_CODE=1 in the
# container command, so the prompt (and its alarm) never happens. The scorer e0013_score2.py is used unchanged.
# usage: run_verdict.sh <task> <out_dir (container path)> <m>
set -u
TASK=$1; OUT=$2; M=$3
E=/NAS/SJ/actquant/rloop/experiments/E-0038
bash /home1/leesangjun/sbatch/actquant/cpu_job.sh "export HF_DATASETS_TRUST_REMOTE_CODE=1 && pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0013_score2.py --cfgs $E/results/lock/cfg_0.json --panel $E/results/panel/panel_items.jsonl --m $M --tasks $TASK --out $OUT"
