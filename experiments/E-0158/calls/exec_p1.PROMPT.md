# E-0158 p1 — does an error in the recurrent state enlarge the next quantizer scales, and does that loop drive the drift?
Plan step: user: "1은 해봐"
Open items: user G-92 -> scale feedback on fixed tokens from a shared prefix -> decides whether a cost model needs a scale-feedback term or only accumulated rounding
Advances: G-80 state cost model — theory (which mechanism makes the state drift)
Grounding: none — the gates of scouts/261219-0458-IP4E searched this on 12-19; nearest arXiv:2610.15139 sections 5, 8, 10 (tying the scale to the fp state removes the norm growth on smaller GDN models and recovers 1.8 of 5.4 excess nats)
Analysis: PW-S8 re-encodes the old state with a group scale taken from its current values, so an inflated state gets a larger step, larger rounding error and possibly a still larger state. The alternative is plain accumulation: errors add up while the scale only follows. E-0157 p1 measures state norms under the whole plan; it does not log scales and cannot separate the two. Unknown: the size of the loop on our codec and model at 2-3 bits.
Derivation: none — the mechanism's derivation is S4 of plan 1219-0547-G_80, after the evidence
Feeds: D1 state cost model — whether the per-head price needs a scale-feedback term, and its growth rate
Contrast: attribution, scale source only: scales from the quantized state (deployed) vs scales from the fp32 state at the same token; widths, codec, queue, tokens and KV identical
Reference: fp32-state run on the same tokens (W4 + K3)
Prediction: feedback: after the switch the scale ratio grows over tokens and the fp32-scale arm removes most of the norm growth (as arXiv:2610.15139 on smaller models) vs strongest rival, plain accumulation: both arms drift alike. Units: 24 traces, paired by trace; report the standard error.
Contribution: none — a cause analysis; the fp32-scale arm is an oracle, not a deployable method
Stop if: fp32 against itself gives a scale or norm ratio other than 1, or the fp32-scale arm applied to the fp32 state changes nothing it should not (no-op check fails) -> fix once, else report; or the plan file's hash differs from the lock.
Executor: sonnet.

Where: gs15 container aqrl_main through `ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -s' < script`. New folder /SSD/actquant_rloop/E-0158 with copies. E-0157 p1 is running now with the harness this needs: read and COPY its code (experiments/E-0157/code, /SSD/actquant_rloop/E-0157), never edit its folder or its processes. One GPU of 0-7 that shows < 100 MiB right before launch; E-0156 and E-0157 run there too. Never sacct, pkill -f, pgrep -f, find /; print no environment variables; kill only exact PIDs you started. Detached runs with START / EXIT stamps and submitted / eta / end lines in experiments/E-0158/jobs.jsonl (run_id starts with E-0158-). Delete raw state dumps when the per-head numbers are saved; keep free disk above 150 GB.

Work, 24 traces c24 (non-benchmark), real cache path in 128-token chunks, K3 KV and W4 in every arm. The codec advances every token as deployed; log on a fixed grid of at most one point per 128 tokens. Name each difference from the deployed path.
 1. Shared prefix: run with fp32 state to token 2,048, then switch. Arms from the same snapshot and the same later tokens: F (fp32), P (P52DB7, deployed scales), Y (P52DB7, scales computed from F's state at the same token; codes may clip, so log the clipped share and give Y's scale no other change). Second switch point 4,096 as a replicate.
 2. Per head and grid point: scale ratio to F, norm ratio to F, direction error after removing the best scalar multiple, rounding step. GDN layer 22 head 16 separately, and the distribution over all 768 heads by width.
 3. Answers with intervals over traces: (a) does the scale ratio of P rise after the switch, for how many heads; (b) how much of P's norm growth and of its direction error does Y remove; (c) is the growth geometric or linear (compare the two fits on held-out traces, no other fits).
 4. Harm, diagnostic only: output distance to F of P and Y on the same tokens. Say plainly that this is not accuracy and that Y is not deployable.
 5. Only if P shows growth: the same for P73HX1017.
What follows: loop shown (a rises and Y removes most of the norm growth) -> a scale-feedback term goes into the mechanism of plan S4; drift without the loop -> accumulation is the account; growth only in norm and not in direction error or output distance -> the loop exists but the readout norm hides it.
Budget: 4 GPU-h. Write results/probes/p1.md (English, answer first, every check with its number) and one section in report.md. Do not commit. Clean your temp files.
