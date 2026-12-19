Executor: sonnet.

**This call (p1) = build and qualify the two remedies, then lock and launch the scoring.**
1. Start from E-0170's engine (experiments/E-0170/results/probes/p1.md, code/patch170.py, d170.py; gs15 /SSD/actquant_rloop/E-0170/eng) and E-0171's work if its p1.md exists (bit-identical faster kernel): add A1 SR-q and B2 direct decode behind the same constexpr switch; switch off = original bit for bit (E-0170 sha256 check).
2. Reference parity (torch) and the forced-replay state-error screen on E-0170's two captures (rtn, quad, iid, SR-q, B2) at 255 / 511, as E-0170 p1 item 1.
3. HX1017 plan: experiments/E-0159 / gs15 E-0169/p4/PLANS/HX1017.pt; ledger 6,997,856 B for all four arms (+ counters as charged by the fixed text).
4. Lock (results/lock/LOCK173.json) before any verdict row: arms, plan hash, code hashes, the E-0169 MATH/ZebraLogic manifests (unchanged), seeds 162001/162002, analysis (paired, item-clustered, the fixed text's margins). Reuse nearest-HX1017 rows from E-0169 p4/score only if the decode path is bit-identical; else rerun.
5. Throughput: matched-workload tok/s for nearest, quad, SR-q, B2 on one GPU alone (same fixed row mix).
6. Launch the scoring queue (one worker per GPU) on the GPUs available under Where; write results/probes/p1.md with run ids, eta,  (collect + analysis commands), status: launched.
Budget of this call: 30 GPU-h incl. scoring.

**All calls.** "It is large", "not built yet" or "the harness is missing" is no stop condition; only the fixed text's `Stop if:` is; a deployment figure never stops a scientific step. Preflight first, then code, run, check, repair, go on.

**Rules.** Never sacct, scontrol write batch_script, pkill, killall, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN; print no environment variables; kill only exact PIDs you started. Never shorten a generation: 16,384 tokens from the original prompt. Long-input tasks are deferred (user G-99): no RULER. Never edit E-0163..E-0172 folders: copy. Commit nothing.

**Where.** gs15 inside aqrl_main: `ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -s' < script`. gs15 GPU 0 belongs to E-0171 and GPUs 1-7 to E-0172 until their release lines (experiments/E-0171/jobs.jsonl, E-0172/jobs.jsonl): take a gs15 GPU only after its release line and < 100 MiB for 60 s. Before that, GPU work goes to Slurm RTXPro6000 (`-p RTXPro6000 -q normal`, tf5 image via experiments/E-0098/code/slurm98.sbatch: bitwise equal to gs15; job scratch /local-data/user-data/leesangjun/job_<id>; up to 4 jobs; 4 CPU per GPU; no --time); copy what a job needs to /data-store1/leesangjun/SSD/SJ/actquant_rloop/<E>. Record every run in jobs.jsonl (run_id, where, gpus, status, eta).
