# E-0156 p2 — continuation of p1: finish the published-baseline comparison (PACE arm, 7 MB adaptations, seeds, checks, retrieval)
Plan step: 1219-0547-G_80 S1
Basis: retry experiments/E-0156/calls/exec_p1.PROMPT.md
Already measured: experiments/E-0156/results/probes/p1.md — plans and bytes for STEP+PW, GGA+PW and the Eq. 8 DP at 5.79 bits per value, the item lock, and 16 detached scoring jobs. It has no accuracy read yet. Open: PACE, the 7 MB adaptations, seeds 4-7, parity, measured peak, retrieval.
Open items: the unfinished stages of exec_p1.PROMPT.md -> the same decision (which method every later contest must beat)
Advances: none — the published baselines decide which method every later contest must beat (agreed plan step S1); nothing here is credited to a method of ours
Grounding: none — published methods run as stated; process/frontier.md state rows 1-3
Analysis: as in p1. Added by p1: by the Eq. 8 price STEP costs 18 x the DP and GGA 1.45 x at 5.79 bits; whether accuracy follows that price is what is measured. The scored path of every arm is a fake-quantized state inside the vLLM engine (fq125), so PACE needs the same kind of path and not a packed kernel: p1's "unsupported" rested on the missing packed kernel.
Derivation: none — published rules, no own model is tested here
Feeds: D1 state cost model — fixes the strongest rival price that a new per-head cost must beat
Contrast: attribution, allocation rule (STEPQuant; PACE with its own codec and buffer; GGA+PW rule) vs the DP over clean 2K Eq. 8, at equal bytes
Reference: W4 + K3 with fp32 state (ceiling on the same items), and the Eq. 8 DP as the bar
Prediction: none — feasibility: whether PACE-4/8 runs faithfully in the scored path at a common byte cap; for the order only the priors of p1's brief exist
Contribution: none — baselines only; no method of ours is in this test
Reach: as in p1's brief (about +2.5 above the DP at 5.79 bits; up to +9.1 seen at 6,998,368 B)
Added: the third 7 MB arm, an Eq. 8 DP with the menu {2,4,6,8}, because the STEP and PACE prices have no 3-bit entry and P52DB7 may use 3 bits; it separates the price from the menu. No addition changes the plan's branch.
Stop if: the PACE path fails its check against the repository's own codec (step 2) after one fix -> report PACE as unsupported and go on with the rest; the projected total of E-0156 passes 64 GPU-h -> drop seeds 4-7 of the arms already separated, then report.
Executor: sonnet.

Where, rules and tools: exactly those of calls/exec_p1.PROMPT.md ("Where:" paragraph) and the commands in p1.md "## Continue". The 16 jobs of p1 are running: do not touch them or the files they read. Copy before you edit (a new code folder code_p2 on gs15). E-0157 uses GPUs 5 and 6 at times: check < 100 MiB right before each launch. Use every free gs15 GPU; when more than 8 jobs wait, send the rest to Slurm RTXPro6000 (at most 4 queued). Mirror every submitted / eta / end line to experiments/E-0156/jobs.jsonl in the repository (p1 left it only on gs15).

Work, in this order; start what can run while the next thing is built:
 1. At once, 6,998,368 B, W4 + K3, the locked items, seeds 0-3, both tasks: P52DB7 (menu with 3 bits), Eq. 8 DP menu {2,4,6,8}, DP over the STEP price, DP over the PACE price (p1's adaptation plans). Append them to a second lock file before launch; never edit lock_p1.json.
 2. PACE-4/8 in the scored path: a copy of fq125 with PACE's own state update, taken from the public repository (StateQuant, read at the commit p1 names): affine codec, key-axis heads with a quarter at 8 bit, its transform, periodic rounding every d_P tokens, INT8 write buffer, reads that include the buffered writes. Check on a real trace: the state and readout against the repository's codec at several tokens, per head, with the largest relative error stated; a zero-bit-change version must equal fp32. Bytes 6.44 bits per value by the paper's Eq. 6. State every deviation. Then score PACE-4/8, the Eq. 8 DP and GGA+PW at that cap (p1 built the two plans), same items and seeds. The fp32 ceiling is shared.
 3. When p1's 16 jobs end: code/ana156.py; then seeds 4-7 for the arms whose paired interval against the DP still contains 0, with the DP and the fp32 ceiling. Score MATH with finalize87 from the stored outputs and also give the score121 number; if they differ on any row, show the rows.
 4. Checks that p1 left out: fp32 state against itself gives zero; the STEP plan's codec in the engine against the repository's `fit` on one trace; measured memory of the state per sequence where the engine can report it, else say that bytes are by formula.
 5. Retrieval: RULER-hard 8 / 16 / 32K for the arms at 5.79 and 6.44, on this project's existing runner; enough items for a half-width of about 5 points, else report the half-width.
 6. Read 5 outputs of the worst arm at each byte point and say how it fails.
Report (results/probes/p2.md, English, answer first) per byte point and task: accuracy, cap-hit rate, length bins, paired difference from the DP with item-clustered 95 % intervals, plain and simultaneous, published comparisons apart from adaptations, MATH apart from ZebraLogic, and which branch of the plan the numbers match. Say that the ZebraLogic grids are an easier mix than in earlier tables.
Budget: E-0156 in all 64 GPU-h. If your call must end first, leave the queue detached and a `## Continue` section with exact commands.
One section in report.md. Do not commit. Clean your temp files; keep score files.
