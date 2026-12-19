Executor: sonnet.

**This call (p1) = build A1 (own-rollout exit-hazard pricing + MCKP re-plan) and its inputs; freeze P_final and all rankings; no verdict row.**
1. Inputs from E-0172 p1 (running until about 11:00: experiments/E-0172/results/probes/p1.md when done): the 512 disjoint DeepScaleR prompts, the 16-plan pool, select172.json (E172_ctl). Until they exist, build and test the code: free-running rollout on the fit prompts, post-conclusion window W_r, forced replay with single-head moves (16 variants per batch sharing earlier layers), paired (mean - 2 SE) filter, byte-neutral MCKP at <= 6,998,368 B (Eq. 8 DP code: experiments/E-0167/code).
2. Run k = 0, 1 exactly as the fixed text says; freeze P_final and the plan rankings (Eq. 8, empty-history, A1) in results/lock/ before any benchmark row.
3. FP167 plan from experiments/E-0167; DB7, G7, HX1017 from E-0169 p4/PLANS.
4. Manifests: E-0172's fresh MATH / ZebraLogic sets (never E-0169's). Build the scoring queue for the six arms (unique plans scored once), lock (LOCK174.json), launch when GPUs are free under Where; results/probes/p1.md with , status: launched (or status: prepared if no GPU is free).
Budget of this call: 40 GPU-h incl. scoring.

**All calls.** "It is large", "not built yet" or "the harness is missing" is no stop condition; only the fixed text's `Stop if:` is; a deployment figure never stops a scientific step. Preflight first, then code, run, check, repair, go on.

**Rules.** Never sacct, scontrol write batch_script, pkill, killall, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN; print no environment variables; kill only exact PIDs you started. Never shorten a generation: 16,384 tokens from the original prompt. Long-input tasks are deferred (user G-99): no RULER. Never edit E-0163..E-0172 folders: copy. Commit nothing.

**Where.** gs15 inside aqrl_main: `ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -s' < script`. gs15 GPU 0 belongs to E-0171 and GPUs 1-7 to E-0172 until their release lines (experiments/E-0171/jobs.jsonl, E-0172/jobs.jsonl): take a gs15 GPU only after its release line and < 100 MiB for 60 s. Before that, GPU work goes to Slurm RTXPro6000 (`-p RTXPro6000 -q normal`, tf5 image via experiments/E-0098/code/slurm98.sbatch: bitwise equal to gs15; job scratch /local-data/user-data/leesangjun/job_<id>; up to 4 jobs; 4 CPU per GPU; no --time); copy what a job needs to /data-store1/leesangjun/SSD/SJ/actquant_rloop/<E>. Record every run in jobs.jsonl (run_id, where, gpus, status, eta).
