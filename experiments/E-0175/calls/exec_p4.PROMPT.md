# E-0175 p4 — fix the qual stage paths and rerun the p3 chain on gs15 GPU 0
Plan step: 1220-0838-G_80 S1
Method: unchanged — arXiv 2609.39185 Weyl dither and plain stochastic rounding (arXiv 2611.01864), run as published, experiments/E-0175/results/probes/p1.md; the number decides whether any computed rounding of ours beats the published controls
Contribution: existing — 2609.39185 Weyl dither and stochastic rounding
Basis: retry exec_p3.PROMPT.md
Failed because: p3 chain ran on GPU 6 (00:19 container clock) but qual.sh could not write its logs: "code/stages/qual.sh: line 5: out/ledger_hx_dm0.log: No such file or directory" for every stage (rc 1 t_dm6, ledger_hx_dm0/5/6), so chain175 stopped at "t_dm0 sha not c8bd92c0" with nothing qualified (/SSD/actquant_rloop/E-0175/out/chain.log, qual.out); changed: fix the working directory / out path in qual.sh and p1all.sh (absolute paths), rerun on gs15 GPU 0 (released by E-0171 p1 at 09:4x), same chain and gates
Already measured: experiments/E-0175/results/probes/p1.md (published rule pinned from the paper, code built and py-compiled; no GPU row), E-0067 (Weyl at 4.75 bit, older engine, hurt); open: whether DM 5/6 kernels compile and match, and their accuracy at HX1017 widths; p2.md (nothing run: GPU 6 busy); p3 chain (qual stage path bug, nothing qualified); p3 chain on GPU 6 (qual stage path bug, nothing qualified)
Analysis: plan 1220-0838-G_80 S1 requires the published controls qualified and scored at HX1017 widths beside E-0173; p1.md `## Continue` lists the exact commands and checks.
Derivation: none — published methods run as published
Contrast: unchanged from p1 (Weyl DM 5, SR DM 6 at HX1017 widths; E-0173's nearest/quad rows as references, read only at analysis)
Prediction: Weyl below quad on MATH (dither added, not subtracted: one-step error variance doubles; E-0067 hurt; p1 brief) vs rival: Weyl at least as good as quad at 2 bit; plain SR within the interval of E-0173 SR-q
Stop if: p1.md's qual checks fail (DM 5/6 phase, kt stage check, t_dm0 sha c8bd92c0, ledger 6,997,856 B), or the kernel DM 5/6 does not compile (report the Triton error; fix only typing of the constants, re-run qual)
Preflight: first stage — p1all.sh qual + replays on GPU 0, then one item per task per arm to a scored row before the queue
Resources: gpus gs15:0; writes 40 GB to /SSD/actquant_rloop/E-0175, free 336 GB (df -h /SSD on gs15); gpu_h 25 of 64; shares E-0171/exec_p1: it wrote a release line for GPU 0 at 09:4x and nvidia-smi shows 3 MiB

Work: follow experiments/E-0175/results/probes/p1.md `## Continue`, but run inside gs15 aqrl_main on GPU 0 (CUDA_VISIBLE_DEVICES=0) instead of Slurm: qual + replays, selftest, mklock175, then workers on GPU 0 (`bash code/queue_score170.sh 0 /SSD/actquant_rloop/E-0175/p3/queue/queue_score175.txt` via docker exec -d + setsid); collect + analysis when E-0173's references exist. Write results/probes/p2.md with `## Continue`; report.md status.

**Where.** gs15 aqrl_main GPU 0 only (released by E-0171 p1; 1-7 = E-0172 until ~11:00, then 3 = E-0176). Check nvidia-smi before launching; if GPU 0 is busy, wait. Slurm only if a slot is free (< 4 aqrl_ jobs). Never edit E-0163..E-0174 folders: copy.
**Rules.** Never sacct, scontrol write batch_script, pkill, killall, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN; kill only exact PIDs you started. Never shorten a generation (16,384 tokens). No RULER (user G-99). Commit nothing. Record every run in experiments/E-0175/jobs.jsonl (start with gpu_ids, eta, end).
