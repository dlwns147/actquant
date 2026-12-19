# E-0163 p1 — does the packed engine equal a frozen GGA+PW-S8 reference that keeps state and queue apart, on all seven 7 MB plans?
Plan step: 1219-1144-G_80 S2
Open items: process/consults/1219-oracle/answer.md: "Freeze the reference and replay the saved fast-decay, same-tile fused-encoder, and FP8 queue failures stage by stage. Expand to all seven arms and the other S2 gates only after this replay passes" -> decides whether the seven-arm 7 MB accuracy contest starts on the packed engine
Advances: G-80 state cost model — test (the gate in front of the 7 MB contest)
Grounding: none — the codec is the published GGA+PW-S8; the reference follows the public StateQuant code
Analysis: experiments/E-0161/results/probes/p1.md: the old scored path fq125 recovers the old state by subtraction from the fp32 sum of state and queue, so in fast-decay heads its tile is rounding noise; the packed tile equals float64 to 1e-23 there. experiments/E-0160/results/probes/p1.md section 2: the public PureWrite also stores state and queue apart. So fq125 is the wrong reference for this (PI and Codex agree). Open: E-0159's 0.008-0.019 % unequal codes on the SAME tile between the fused packed step and fq125's encoder, which E-0161 did not see on its saved cases; and 1-6 unequal fp8 queue bytes in a few heads (b L5 heads 25, 29; b / d 2/20; b 23/12).
Derivation: none — a codec check
Feeds: D1 state cost model — the executed path of every 7 MB accuracy number
Stop if: after stage A one class of mismatch stays unexplained, or one needs a change of the packed kernel that one attempt does not settle -> write stage A and stop; do not start stage B.
Executor: sonnet.

Where: gs15 container aqrl_main through `ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -s' < script`. New folder /SSD/actquant_rloop/E-0163 with copies; never edit another experiment's folder. Any of GPUs 0-7 that shows < 100 MiB right before launch; run independent parts at the same time on different GPUs. Never sacct, scontrol write batch_script, pkill -f, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN, print no environment variables; kill only exact PIDs you started. Detached runs with START / EXIT stamps and submitted / eta / end lines in experiments/E-0163/jobs.jsonl (run_id starts with E-0163-). Smoke on 1 item first.
Reuse: experiments/E-0161/code (par161.py, fq161.py, w3/), experiments/E-0159/code, capture /SSD/actquant_rloop/E-0159/cap/cap_a.pt, experiments/E-0160/code (rep2, the repository-arithmetic path), plans in experiments/E-0159/results/data/plans159.json, item sets experiments/E-0162/results/data/sets162.json.

Stage 0, before any comparison: write the reference down in results/reference.md and freeze it (sha256 of its code and text): recurrence with state and queue apart, operation order and number format of every step that decides a discrete result, scale floors, rounding and saturation, fp8 queue write, queue order and counters, prompt end, 128-token chunk transitions, and the upstream file and commit each line follows. Slow code is fine (torch or plain Triton). Where the public code has two arithmetics (torch, Triton) name the one taken and why. Where the packed engine uses another order of sums, say so here, before the replay. A float64 evaluation beside it locates rounding boundaries; it does not decide parity by itself.

Stage A, the saved failures, stage by stage (input, tile, factors, codes, queue, counters, decoded state, output) against the frozen reference:
 1. fast-decay heads: DB7 6/30, b 5/21, b/d 3/13, 23/12, 2/20 at their worst checkpoints.
 2. E-0159's same-tile class: find the cases that gave 0.008-0.019 %, with the tile the fused kernel really encoded, and say why E-0161 saw none.
 3. fp8 queue bytes: operands before rounding, distance to the rounding boundary, which side follows the frozen rule.
 A mismatch counts as explained only when its cause is shown on the case (e.g. both values within one unit of the last place of a rounding boundary AND the order of sums named in the reference accounts for it). Give the count left unexplained: the gate is 0.

Stage B, only when stage A leaves nothing unexplained:
 1. All seven plans (DB7, HX1017, a, b, c, d, G7), all 24 layers, 4 captured items, resync from identical state at least every 64 steps from step 1 (queue fill and rollover included) and one chain started once over 2,048 steps: unequal codes, factors, queue bytes, counters per width, explained / unexplained.
 2. The real 128-token cache path and the prompt end.
 3. Serving on the contest workload, not a synthetic window: MATH (set A items) and ZebraLogic (the 120 items of E-0156) with refill, K3 KV, cap 16,384, full generations, seed outside the contest seeds, DB7 and G7, about 240 generations each: generated tok/s per RTX PRO 6000 over the whole run and after warm-up, 2 repeats; measured device and process peak at the contest batch; the same for d (most 3-bit heads) once. Write NO accuracy: do not score these rows, keep them in a folder named smoke.
 4. From these timings: GPU-h of the seven-arm contest for MATH 1,020 x 5 and 960 x 3, ZebraLogic 120 x 8, RULER-hard 8/16/32K.
What follows (fixed by the plan): all seven qualify and the design fits 64 GPU-h -> the contest; blocked -> the published comparison at 5.79 bits per value.
Budget: 12 GPU-h. Write results/probes/p1.md (English, answer first, every check with its number) and one section in report.md. Do not commit. Clean your temp files; keep cap_a.pt.
