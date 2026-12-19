# E-0175 p1 — the published rounding methods, run faithfully in our setting, beside E-0173
Plan step: user: "그럼 2609.39185를 반드시 테스트하고 이겨야겠네?"
Method: unchanged — arXiv 2609.39185 (Low-Discrepancy Dither for Quantized Recurrent State Caches: golden-ratio Weyl dither, as published) and plain stochastic rounding (arXiv 2611.01864; NVIDIA Nemotron 3 SSM cache); the numbers are the published-method arms of the S2 contest
Contribution: existing — 2609.39185 Weyl dither and stochastic rounding
Basis: review process/ideas/1220-0719-G_80-S2/select.md
Analysis: CLAUDE.md rule: the strongest existing method is run faithfully in our setting before a contest against it. S2 (E-0173) compares SR-q and B2 against nearest and our quad at HX1017 widths, but no published rounding method is an arm. 2609.39185 was run once, in E-0067, at 4.75 bit inside PW-S8 on the older engine, where it hurt; never at HX1017 / DB7 widths with 2-bit heads on the current 128-token chunk path. Read the paper itself (arXiv abs/pdf 2609.39185) for the exact rule: sequence, where the dither enters, whether it is subtracted on read, scale handling, which state values it touches.
Derivation: none — published methods run as published
Contrast: at HX1017 widths, same engine path, items, seeds and GPU type as E-0173: (1) 2609.39185 dither exactly as the paper specifies (2) plain stochastic rounding on the 2-bit grid with a counter-based RNG, nearest decode. E-0173's nearest and quad rows are the shared references (never re-scored here; read only after E-0173's lock exists, by its analysis).
Prediction: 2609.39185 below quad on MATH (it adds dither without subtracting it: one-step error variance doubles; E-0067 hurt) and plain SR near E-0173's SR-q; vs rival: 2609.39185 at least as good as quad at 2-bit
Stop if: the paper's rule cannot be pinned down from the paper (write exactly what is ambiguous and the two readings, implement the one the paper's equations state) or a state ledger differs from HX1017's 6,997,856 B
Preflight: first stage — one non-verdict item per task per arm through E-0173's launcher to a scored row (or E-0170's launcher if E-0173's is not ready)
Resources: slurm 4; writes 40 GB to /SSD/actquant_rloop/E-0175, free 339 GB (df -h /SSD on gs15); gpu_h 25 of 64

Work:
1. Pin the published rule from the paper (quote the equations in p1.md). Implement both arms behind E-0170 / E-0173's codec switch (switch off = original bit for bit); reference parity; forced-replay state error at 255 / 511 on E-0170's captures beside rtn and quad.
2. Lock (results/lock/LOCK175.json) with E-0169's MATH / ZebraLogic manifests and seeds 162001 / 162002, before any verdict row; analysis = E-0173's (paired, item-clustered), contrasts: each published arm vs quad and vs nearest; tok/s on one GPU, matched row mix.
3. Score on Slurm RTXPro6000 (bitwise equal to gs15) until gs15 GPUs are released (see Where); results/probes/p1.md with `## Continue`; status: launched.

**Where.** gs15 inside aqrl_main for code and checks (`ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -s' < script`); gs15 GPU 0 = E-0171, GPUs 1-7 = E-0172 until their release lines; before that GPU work goes to Slurm `-p RTXPro6000 -q normal` (tf5 image via experiments/E-0098/code/slurm98.sbatch; job scratch /local-data/user-data/leesangjun/job_<id>; 4 CPU per GPU; no --time; up to 4 jobs shared with E-0173/E-0174: coordinate through jobs.jsonl). Never edit E-0163..E-0174 folders: copy.
**Rules.** Never sacct, scontrol write batch_script, pkill, killall, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN; kill only exact PIDs you started. Never shorten a generation (16,384 tokens). No RULER (user G-99). Commit nothing.
