# Brief: step 300 driver (FILL write rule for the state, in the real engine, with widths that go down)
Goal: the same gradual queue as today (method X: every state head at 8 6 4 3 2 bit, every KV head's K / V at 4 3 2 bit, lowered when memory is full), but the stored state is rounded ONCE IN 9 WRITES. Step 299 (held plans) halves the state's KL with it (.477 [.448, .512]); now it must run in real queues: (a) KL replay of given texts, (b) free generation of the counters and the N4 / N8 classes. New files `*300*` in experiments/E-0194/code; no existing file edited (house style: read at run time + text replacement).

## Meaning (must equal meas299b.py, class Plan with q = 1; read it first)
- Every state head has the 8 slots of today's PW queue (k BF16 once a key head, v FP8, two gates, 264 B a slot): SAME BYTES, ledger unchanged. Writes 1 to 8 after a fold go to free slots and are exact but for FP8 of v. The 9th write: decode the stored matrix, apply the 8 slots and the 9th write in order (exact recurrence), encode once at the head's width, all slots empty. Reads see stored matrix + slots, in exact order.
- No write correction under FILL; same codec, scales, RSR; the dither phase goes on by one a FOLD. Take from meas299b.py which count it uses.
- A width change (table entry at token n): fold what is pending, encode at the new width in the same single rounding, slots empty, the count starts again. The KV part is not touched.
- Prefill to decode hand-over: the state after the prompt is encoded once, slots empty.
- The deployed rule must stay available on the same path (switch by env or, better, a flag a ROW, `meta.wr` = "each" | "fill"), so that X and the new arm can stand in one batch. A batch-wide switch is enough if a flag a row would cost speed or time to build: say so.

## What exists
- E-0187 arm Q9 is this rule at fixed widths with a fused kernel (49 % less state time): experiments/E-0187/code (grep Q9: gen187.py, kbench187.py, cmplsm187.py, br187s4.py, mkspecs187.py). Folding for all heads at once at every 9th step is fine.
- Today's path with widths that go down: k235.sh (replay of given texts; `gs14b.sh GPU k235.sh q179c50V_v1`), k194.sh / gs14c.sh (free generation; X's specs), what they call (go207.py, joint207.py, state207.py, fuse207.py, kern207.py, verify207.py), k285.sh / go285.py / kern285.py as an example of a copy with a changed kernel. brief285.md tells the forms.
- Specs: mk301.py (replay, real queues, arms X P Q), info301.json.

## Outputs
As today (sx.npz with KL against the reference row, jsonl for free generation, steps, ledger check by a verify300.py). Tokens a second and the state's kernel time in the log, beside the deployed rule.

## Smoke `s300` (own mk script, <= 8 rows, <= 1,500 new tokens; prints `s300 SMOKE PASS`)
1. deployed rule on the new path = the present path, bitwise (or say what differs and why);
2. FILL against a plain torch replay of 2 layers by meas299b.py's class (same inputs, widths going 8 > 4 > 3 > 2 at given tokens): relative error of the stored total after every fold and of the reads below 1e-3, or the reason;
3. stored codes do not change between folds; no NaN / inf; ledger bytes = today's; cap never passed.
Runner `k300.sh`: `s300`, replay specs `q179c50V_f*`, free-generation specs `q179?50F*`, `q179?60F*` (counters specs: see how X's counters runs of step 269 were made and named, serve those too).

## Rules
You never start or wait on a GPU run: hand back the exact commands (through `gs14b.sh '{gpu}' k300.sh s300`), I start them. CPU tests under 2 min yourself (login node: host python3 3.9, numpy, no torch, one process); heavier ones hand back. Never read ssh keys, ~/.claude or tokens; never kill or search processes by pattern; no search from the root folder; delete nothing you did not make; no Slurm. Comments: a docstring that says what and why. Hand back: files, choices and why, open issues, the smoke command with the expected line. Fast: the replay path first (hand it back as soon as it is ready), free generation second.
