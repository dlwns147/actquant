# E-0175 p3 — same as p2, but launch a waiting launcher on GPU 6 instead of polling and stopping
Plan step: 1220-0838-G_80 S1
Method: unchanged — arXiv 2609.39185 Weyl dither and plain stochastic rounding (arXiv 2611.01864), run as published, experiments/E-0175/results/probes/p1.md; the number decides whether any computed rounding of ours beats the published controls
Contribution: existing — 2609.39185 Weyl dither and stochastic rounding
Basis: retry exec_p2.PROMPT.md
Failed because: p2 found GPU 6 held by an E-0172 short-queue job and stopped without launching (results/probes/p2.md); changed: start a launcher in aqrl_main (docker exec -d + setsid) that waits until GPU 6 shows < 100 MiB three times, then runs p1all.sh, the selftest, mklock175 and the scoring worker on GPU 6, as E-0176 does with code/queue176.sh; record start with that eta, and end the call once launched
Already measured: experiments/E-0175/results/probes/p1.md (published rule pinned from the paper, code built and py-compiled; no GPU row), E-0067 (Weyl at 4.75 bit, older engine, hurt); open: whether DM 5/6 kernels compile and match, and their accuracy at HX1017 widths; p2.md (nothing run: GPU 6 busy)
Analysis: plan 1220-0838-G_80 S1 requires the published controls qualified and scored at HX1017 widths beside E-0173; p1.md `## Continue` lists the exact commands and checks.
Derivation: none — published methods run as published
Contrast: unchanged from p1 (Weyl DM 5, SR DM 6 at HX1017 widths; E-0173's nearest/quad rows as references, read only at analysis)
Prediction: Weyl below quad on MATH (dither added, not subtracted: one-step error variance doubles; E-0067 hurt; p1 brief) vs rival: Weyl at least as good as quad at 2 bit; plain SR within the interval of E-0173 SR-q
Stop if: p1.md's qual checks fail (DM 5/6 phase, kt stage check, t_dm0 sha c8bd92c0, ledger 6,997,856 B), or the kernel DM 5/6 does not compile (report the Triton error; fix only typing of the constants, re-run qual)
Preflight: first stage — p1all.sh qual + replays on GPU 6, then one item per task per arm to a scored row before the queue
Resources: gpus gs15:6; writes 40 GB to /SSD/actquant_rloop/E-0175, free 336 GB (df -h /SSD on gs15); gpu_h 25 of 64; shares E-0172/exec_p1: its GPU 6 worker ended (short queue done; long queue runs on 1,2,4,5,7), nvidia-smi shows 0 MiB at 08:5x

Work: follow experiments/E-0175/results/probes/p1.md `## Continue`, but run inside gs15 aqrl_main on GPU 6 (CUDA_VISIBLE_DEVICES=6) instead of Slurm: qual + replays, selftest, mklock175, then workers on GPU 6 (`bash code/queue_score170.sh 6 /SSD/actquant_rloop/E-0175/p3/queue/queue_score175.txt` via docker exec -d + setsid); collect + analysis when E-0173's references exist. Write results/probes/p2.md with `## Continue`; report.md status.

**Where.** gs15 aqrl_main GPU 6 only (GPU 0 = E-0171, 1,2,4,5,7 = E-0172, 3 = E-0176). Check nvidia-smi before launching; if GPU 6 is busy, wait. Slurm only if a slot is free (< 4 aqrl_ jobs). Never edit E-0163..E-0174 folders: copy.
**Rules.** Never sacct, scontrol write batch_script, pkill, killall, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN; kill only exact PIDs you started. Never shorten a generation (16,384 tokens). No RULER (user G-99). Commit nothing. Record every run in experiments/E-0175/jobs.jsonl (start with gpu_ids, eta, end).
