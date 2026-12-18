# E-0156 p3 — continuation: PACE-4/8 in the scored path, and the codec checks p1 and p2 left out
Plan step: 1219-0547-G_80 S1
Basis: retry experiments/E-0156/calls/exec_p2.PROMPT.md
Already measured: experiments/E-0156/results/probes/p2.md — the four 7 MB arms are locked and queued behind p1's jobs, nothing read. experiments/E-0156/results/probes/p1.md — plans and bytes for STEP+PW, GGA+PW and the Eq. 8 DP at 5.79 bits per value, the item lock, and 16 detached scoring jobs. It has no accuracy read yet. Open: PACE, the 7 MB adaptations, seeds 4-7, parity, measured peak, retrieval.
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
Added: none
Stop if: the PACE path fails its check against the repository's own codec (step 1) after one fix -> report PACE as unsupported and go on with the rest; the projected total of E-0156 passes 64 GPU-h -> drop seeds 4-7 of the arms already separated, then report.
Executor: sonnet.

Where, rules and tools: exactly those of calls/exec_p1.PROMPT.md ("Where:" paragraph) and the commands in p1.md "## Continue". The 16 jobs of p1 are running: do not touch them or the files they read. Copy before you edit (a new code folder code_p2 on gs15). E-0157 uses GPUs 5 and 6 at times: check < 100 MiB right before each launch. Use every free gs15 GPU; when more than 8 jobs wait, send the rest to Slurm RTXPro6000 (at most 4 queued). Mirror every submitted / eta / end line to experiments/E-0156/jobs.jsonl in the repository (p1 left it only on gs15).

Work, only this; the accuracy analysis, seeds 4-7 and retrieval belong to a later call:
 1. PACE-4/8 in the scored path (the one large item; start here). In a new folder code_p3 on gs15, a copy of fq125 with PACE's own state update, taken from the public repository (StateQuant, at the commit p1.md names): affine codec, key-axis heads with a quarter of heads at 8 bit (results/pace48_masks.json), its transform, periodic rounding every d_P tokens, INT8 write buffer, reads that include the buffered writes. The scored path fake-quantizes: the rounded values must be PACE's, the storage need not be packed.
    Check before any scoring, on one real trace, against the repository's codec: state after rounding and readout at several tokens, per head, largest relative error stated; with rounding switched off it must equal fp32 state; prompt end, batch rows of different lengths and preemption handled as the engine handles them for the other arms.
    Bytes: the paper's Eq. 6 (6.4375 bits per value in p1.md section 3). State every deviation.
    Smoke 2 items per task, then queue PACE-4/8, the Eq. 8 DP and GGA+PW at the 6.44 cap (p1 built those two plans), locked items, seeds 0-3, both tasks, in a third lock file written first. Queue them behind the jobs already waiting; GPUs 5 and 6 when E-0157 leaves them free (< 100 MiB).
 2. While that builds or runs: fp32 state against itself gives zero in the scored path; the STEP plan's codec in the engine against the repository's `fit` on one trace; state memory per sequence if the engine reports it, else say that bytes are by formula.
 3. Extend a copy of ana156.py to the arm names of p2 and p3 (several byte points, each against the DP at its own cap, the fp32 ceiling shared; finalize87 and score121 both). Test it on finished files for the code path only and write no accuracy into p3.md.
Waiting inside the call: poll in foreground chunks under 10 minutes; end the call only when step 1 is queued or has failed its check after one fix.
Report: results/probes/p3.md (English, answer first, each check with its number) and one section in report.md, with a `## Continue` section. Mirror submitted / eta / end lines to experiments/E-0156/jobs.jsonl.
Budget: E-0156 in all 64 GPU-h; this call at most 3 GPU-h before the scored queue. Do not commit. Clean your temp files; keep score files.
