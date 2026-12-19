Basis: retry exec_p1.PROMPT.md
Failed because: code/selftest173.py line 9 `assert torch.equal(D.enc_dec_srq(lv * s, s, D.u_quad(t, psi)), lv * s)` fails at t = 0 (log of E-0173-p1-replay-zebra, results/logs/); changed: find whether enc_dec_srq or the test is wrong (exact grid levels must map to themselves for every u in [0,1)), fix it, re-run the self-test on CPU in aqrl_main before any GPU stage
Analysis: p1 built SR-q and B2 and a lock; the first Slurm stage failed in the self-test; qual / score were cancelled by the PI (jobs.jsonl). The lock must be re-hashed if code changes (before any verdict row: allowed).
Derivation: none — a code fix
Stop if: the fix changes quad / iid / nearest paths (DM 0, 1, 2 must stay bit-identical: sha check t_dm0 `c8bd92c0…`)
Preflight: first stage — selftest173 passes on CPU in aqrl_main on gs15, then the qual job's DM=0 sha check
Resources: slurm 4; writes 20 GB to /SSD/actquant_rloop/E-0173, free 339 GB (df -h /SSD on gs15); gpu_h 28 of 64
Work: fix, self-test, re-hash the lock (note the change), resubmit qual + replays + score with new run ids. GPUs: gs15 GPU 0 after E-0171's release line, GPUs 1-7 after E-0172's release line (expected about 10:00 / 11:00: check experiments/E-0171/jobs.jsonl and E-0172/jobs.jsonl; < 100 MiB for 60 s); prefer gs15 once free (Slurm estimates were 21:17 today to 05:49 tomorrow), else Slurm RTXPro6000 (up to 4 aqrl_ jobs shared with E-0174 / E-0175). Update results/probes/p1.md's `## Continue` in a new results/probes/p2.md; status: launched.
Rules: as p1 (operations_p1.md). Commit nothing.
