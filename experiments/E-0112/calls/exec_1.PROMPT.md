# Executor: E-0112 exec_1 (CPU byte replay; zero GPU)
Implement and run experiments/E-0112/prereg.md, then stop; fill experiments/E-0112/report.md ("## exec_1"). Project root
/login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn, ~30 min. CPU only (login node python3 or a Slurm cpu job): no GPU.
Rows: experiments/E-0108/results/gs15 (MATH: analysis/math_scores.jsonl has n_gen / L / stopped / correct per arm; zebra_prod/zebra_scores.jsonl),
E-0109 rows (experiments/E-0109/results). Byte model: experiments/E-0108/code/joint108.py kv_bytes / ST (copy). GPU memory: 96 GiB minus
the engine98x weights + workspace (experiments/E-0098/report.md "## exec_22" peak figures; state the number used).
Write code/replay112.py, results/table.md: per policy and memory pool: mean / max admitted concurrency, decode steps to finish all requests,
pooled accuracy of the admitted requests; the PARK decision line (extra admission yes / no, at which pressure). Write only in experiments/E-0112.
