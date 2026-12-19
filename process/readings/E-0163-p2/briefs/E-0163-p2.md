# E-0163 p2 — the one correction for the 7 MB path (no recomputed tile in pass 2), the real chunk path, and the corrected cost
Plan step: 1219-1144-G_80 S2
Basis: reading process/readings/E-0163-p1
Already measured: experiments/E-0163/results/probes/p1.md — stage A 0 unexplained; seven plans 0 unexplained but one 8-bit element in HX1017, c and d (layer 1, t = 3, item 3, head 14), which disappears with RC=0 on HX1017; 128-token chunk transitions not run; cost table wrong: it ADDS the two alternative MATH designs (1,020 x 5 and 960 x 3) and charges RULER-hard 0.96 GPU-h per plan, while E-0162 and E-0159 give 0.96 for all seven.
Open items: the plan's S2 ("one cause-specific correction"; "Prioritize the complete low-rate contest") and process/readings/E-0163-p1/reading.md `does_not_show`: "The reported toggle covers the saved HX1017 case. Coverage across arms, throughput with the extra tile reload, and matched serving peak remain unverified" -> decides whether the seven-arm 7 MB contest starts
Advances: G-80 state cost model — test (the gate in front of the 7 MB contest)
Grounding: none — a codec check of our own engine
Analysis: RC=1 computes the tile a second time in pass 2 instead of keeping it; the two computations may differ in the last place, so the codes of pass 2 can belong to another tile than the factors of pass 1. With RC=0 both passes read one tile, so this class cannot occur by construction. Open: its speed, and that nothing else appears. Corrected cost from p1's own scaling (0.71 x the old unit cost at B = 120, 0.55 x at B = 240): 1,020 x 5 about 44 / 34 GPU-h in all, 960 x 3 about 29 / 23.
Derivation: none — a codec check
Feeds: D1 state cost model — the executed path of every 7 MB accuracy number
Stop if: with RC=0 (or a pass 2 that reads the stored tile) any mismatch stays unexplained under results/reference.md as frozen -> write it and stop; no second correction.
Executor: sonnet.

Where: as in calls/exec_p1.PROMPT.md, same folder /SSD/actquant_rloop/E-0163. GPUs 0-4 (E-0164 uses 5-7). Never sacct, scontrol write batch_script, pkill, killall, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN, print no environment variables; kill only exact PIDs you started (the last call broke this with pkill -x: do not). Detached runs with START / EXIT stamps and submitted / eta / end lines in experiments/E-0163/jobs.jsonl (run_id starts with E-0163-). Smoke on 1 item first. Scripts that only count or compare finish in about a minute.

Work:
 1. RC=0 for the width classes that need it (all widths unless you can show a class never recomputes). Repeat stage B1 of p1 for all seven plans with the same checkpoints, script and frozen reference (check its sha256 first): unequal and unexplained, per width. Gate: 0 unexplained.
 2. The real 128-token cache path: prompt chunks and the transition from chunk to single-token decoding, with the queue carried over, against the reference, 4 items, at least two chunk boundaries, for DB7, d and G7.
 3. Serving with RC=0 on p1's smoke inputs: DB7 and G7 at B = 240 and at the largest batch that fits (E-0159 used 512 rows), 1 repeat each, plus d once at the faster of the two: generated tok/s, peak per plan at one common batch. Compare with RC=1 from p1. No accuracy, rows in smoke/.
 4. Cost table, each design on its own line: MATH 1,020 x 5 and 960 x 3 (alternatives), ZebraLogic 120 x 8, MATH and ZebraLogic timed separately, RULER-hard 0.96 GPU-h for seven plans (from vLLM; run one plan once on the packed engine if it supports the prompts, else say so).
 5. Remove the triton_E-0163-* cache folders of finished jobs and your own temp files; keep results, smoke and cap_a.pt.
What follows (fixed by the plan): all seven qualify and a design fits 64 GPU-h -> the contest; else the published comparison (E-0164 checks it at the same time).
Budget: 8 GPU-h. Write results/probes/p2.md (English, answer first, every check with its number) and one section in report.md. Do not commit.
