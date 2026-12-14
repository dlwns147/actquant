# E-0128 p2u — run the p2s strided-JSD fidelity jobs on gs15 GPU 2 (and 4 once p3g releases it), analyze
Read experiments/E-0128/report.md "## probe p2s" and "## probe p2t" (5 run definitions, exact command, ana_p2s.py). D-108: no decode replay.
1. GPU 2 is free (E-0122 ended). Fresh-free check right before each launch; allowed GPUs: 2, and 4 only after the E-0128 p3g run on it has ended (its end line in experiments/E-0128/jobs.jsonl). Never 0,1,3,5,6,7.
2. Run full128 first, then full32, s40_8, s40_16, s40_128_32 (one per GPU at a time). Launch/end lines in experiments/E-0128/jobs.jsonl.
3. Once full128 runs on gs15, scancel ONLY our pending Slurm jobs among 1785261 1785262 1785263 1785264 1785265 (check squeue -u $USER for those exact ids first).
4. Then ana_p2s.py -> results/p2s/tables.md; Spearman vs accuracy (all / no-compaction cells), per-cap argmin vs accuracy argmin, Spearman vs stored p6 last512, s/plan per stride; verdict line: which stride (if any) is the search score next to fast128. Korean section "probe p2u". Budget <= 5 GPU-h. Work through all steps; no questions.
