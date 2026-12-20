# E-0175 p5 — score and analyse the finished Weyl and SR generations
Plan step: 1220-1342-G_80 S2
Method: unchanged — arXiv 2609.39185 Weyl dither and plain stochastic rounding (arXiv 2611.01864), run as published, experiments/E-0175/results/probes/p1.md; the number decides whether any computed rounding of ours beats the published controls
Contribution: existing — 2609.39185 Weyl dither and stochastic rounding
Basis: retry exec_p4.PROMPT.md
Failed because: not a failure — p4 fixed the paths; the PI relaunch E-0175-p5-chain (E-0170/p1 code copied into E-0175/p1) qualified (qual ok, lock written 10:14 KST) and its GPU 0 worker finished all scoring generations (worker rc 0, 15:03 KST; /SSD/actquant_rloop/E-0175/out/chain.log); changed: no GPU work — collect, score and analyse the Weyl (DM 5) and plain SR (DM 6) rows against E-0173's nearest/quad references at HX1017 widths on the same items and seeds, check whether plain SR shows the SR-q/B2 replay defect E-0173 found (error ~3.7x nearest, identical curves), write results/probes/p5.md and close the report
Already measured: experiments/E-0175/results/probes/p1.md (published rule pinned from the paper, code built and py-compiled; no GPU row), E-0067 (Weyl at 4.75 bit, older engine, hurt); open: whether DM 5/6 kernels compile and match, and their accuracy at HX1017 widths; p2.md (nothing run: GPU 6 busy); p3 chain (qual stage path bug, nothing qualified); p3 chain on GPU 6 (qual stage path bug, nothing qualified)
Analysis: plan 1220-1342-G_80 S2 requires the published controls qualified and scored at HX1017 widths beside E-0173; p1.md `## Continue` lists the exact commands and checks.
Derivation: none — published methods run as published
Contrast: unchanged from p1 (Weyl DM 5, SR DM 6 at HX1017 widths; E-0173's nearest/quad rows as references, read only at analysis)
Prediction: Weyl below quad on MATH (dither added, not subtracted: one-step error variance doubles; E-0067 hurt; p1 brief) vs rival: Weyl at least as good as quad at 2 bit; plain SR within the interval of E-0173 SR-q
Plan: the open fact is whether Weyl or plain SR beats quad at HX1017 widths; all rows are generated, so one analysis call scores both arms and decides whether published rounding controls stay below quad (rounding line closed) or not (quad is not the strongest control)
Stop if: any row missing or the lock hash differs from out/mklock.log; report the gap, do not rerun
Preflight: none — analysis of finished generations only
Resources: none; writes 1 GB to experiments/E-0175, free 49 GB (quota line in watch --ok); gpu_h 0 of 64

Work: copy /SSD/actquant_rloop/E-0175/out score jsonl to experiments/E-0175/results (gzip files over 20 MB), score with E-0173's scorer (copy, never edit E-0173), paired item bootstrap per task, MATH length strata, cap rates and finished accuracy per arm; jobs.jsonl end line for E-0175-p5-chain (done, 15:03 KST, GPU 0 released).
