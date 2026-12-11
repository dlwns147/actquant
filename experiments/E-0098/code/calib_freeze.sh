#!/bin/bash
# E-0098 calibration + challenger freeze (needs GPUs: NOT run in exec_2). Run from experiments/E-0098 after `source code/env.sh`. Never starts a job by itself: launch each stage with code/job.sh on a GPU the PI assigned.
#   stage 1 (1 GPU, ~1.5 GPU-h est.)  bash code/job.sh E-0098-sens  <gpu> 'python $E98/code/sens98.py 0'                      -> results/sens/sens.json   (48 samples x 2,048 tokens: Taylor sensitivity, KVTuner pair errors, MultiAlloc token curve)
#   stage 2 (1 GPU, ~6-10 GPU-h est.) bash code/job.sh E-0098-freeze <gpu> 'python $E98/code/freeze98.py --rows a1,a2,a3,a4,a5 --search-every 4'  -> results/freeze/{rows.json,search_a2.jsonl}
#   stage 2b (1 GPU, exec_4: report.md "## exec_4" / "Needs GPU")  bash code/job.sh E-0098-freeze-a6 <gpu2> 'python $E98/code/freeze98.py --rows a6 --seal-cfgs "2,4;3,3;4,2" --out $E98/results/freeze_a6'
#   --- state rows S1-S4 (exec_3, state98.py). They need the A rows on disk: run after stages 2 and 2b. GPU-h are ESTIMATES: attention per row from the E-0098-freeze log (static ~4-6 s, chain ~12 s per trace); the token loop is UNMEASURED
#   (assumed 1-3 ms per token per recurrent layer at 16 rows, 24 layers). Total ~13-30 GPU-h: above what is left of the 12 GPU-h engineering budget. Run stage 3s first and re-estimate.
#   stage 3s smoke (1 GPU, ~0.7 GPU-h)   A=$E98/results/freeze,$E98/results/freeze_a6
#       bash code/job.sh E-0098-s-smoke16 <gpu> 'python $E98/code/freeze98.py --rows floor,s2 --limit 2 --batch-rows 16 --merge '$A' --out $E98/results/freeze_s_smoke16'
#       bash code/job.sh E-0098-s-smoke1  <gpu> 'python $E98/code/freeze98.py --rows s2 --limit 1 --batch-rows 1  --merge '$A' --out $E98/results/freeze_s_smoke1'      (batch vs single on the real model: compare the shared keys of the two state_scores.jsonl)
#       read "ms per layer-step" and "peak GiB" in the log; raise --batch-rows only if the peak at 16 is below ~45 GiB (memory grows about linearly with rows).
#   stage 3a-3c (1 GPU each, may run in parallel; ~3-7 GPU-h each at 16 rows; 6 distinct pairings x 48 traces = 288 rows per codec)
#       bash code/job.sh E-0098-s1 <gpu> 'python $E98/code/freeze98.py --rows s1 --batch-rows 16 --merge '$A' --out $E98/results/freeze_s1'      (likewise s2 -> freeze_s2, s3 -> freeze_s3)
#   stage 3d (1 GPU, ~5-12 GPU-h; 13 HybridQuant cells x 48 traces = 624 rows)
#       bash code/job.sh E-0098-s4 <gpu> 'python $E98/code/freeze98.py --rows s4 --batch-rows 16 --out $E98/results/freeze_s4'
#   A killed S job resumes from <out>/state_scores.jsonl when relaunched with the same command (new run_id).
#   stage 4 (CPU, seconds)  python $E98/code/freeze98.py --rows none --merge $E98/results/freeze_a6,$E98/results/freeze_s1,$E98/results/freeze_s2,$E98/results/freeze_s3,$E98/results/freeze_s4
#       -> results/freeze/challenger.json; results/challenger.json only when every row is scored on all 48 traces (the A6 pairing and A6 itself included).
# Cost basis: E-0097 long_dnll took 2.2-2.3 s per (trace, component) pass at mean trace length 15.7K (max 32,768); a joint pass costs the same; 48 traces x (1 fp + 1 A1 + 1 A4 + 1 A3 + 1 A3p + 1 A5 + A2 search 12 traces x ~100 configs) ~ 1,500 passes ~ 1 GPU-h; the SealKV
# reference quantizer runs the PyTorch Viterbi for K3 and (without sm_90) K2 / K4: measure on 1 trace first (python $E98/code/freeze98.py --rows a6 --limit 1 --out $E98/results/freeze_a6_smoke).
echo "stages are launched one by one with code/job.sh; see the header of this file"; exit 0
