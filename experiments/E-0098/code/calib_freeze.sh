#!/bin/bash
# E-0098 calibration + challenger freeze (needs GPUs: NOT run in exec_2). Run from experiments/E-0098 after `source code/env.sh`. Never starts a job by itself: launch each stage with code/job.sh on a GPU the PI assigned.
#   stage 1 (1 GPU, ~1.5 GPU-h est.)  bash code/job.sh E-0098-sens  <gpu> 'python $E98/code/sens98.py 0'                      -> results/sens/sens.json   (48 samples x 2,048 tokens: Taylor sensitivity, KVTuner pair errors, MultiAlloc token curve)
#   stage 2 (1 GPU, ~6-10 GPU-h est.) bash code/job.sh E-0098-freeze <gpu> 'python $E98/code/freeze98.py --rows a1,a2,a3,a4,a5 --search-every 4'  -> results/freeze/{rows.json,search_a2.jsonl}
#   stage 2b (1 GPU, ~3 GPU-h est., may run in parallel on a second GPU)  bash code/job.sh E-0098-freeze-a6 <gpu2> 'python $E98/code/freeze98.py --rows a6 --out $E98/results/freeze_a6'
#   stage 3 (CPU, seconds)           python $E98/code/freeze98.py --rows none --merge $E98/results/freeze_a6                          -> results/challenger.json (the rule applied to every scored row)
# Cost basis: E-0097 long_dnll took 2.2-2.3 s per (trace, component) pass at mean trace length 15.7K (max 32,768); a joint pass costs the same; 48 traces x (1 fp + 1 A1 + 1 A4 + 1 A3 + 1 A3p + 1 A5 + A2 search 12 traces x ~100 configs) ~ 1,500 passes ~ 1 GPU-h; the SealKV
# reference quantizer runs the PyTorch Viterbi for K3 and (without sm_90) K2 / K4: measure on 1 trace first (python $E98/code/freeze98.py --rows a6 --limit 1 --out $E98/results/freeze_a6_smoke).
echo "stages are launched one by one with code/job.sh; see the header of this file"; exit 0
