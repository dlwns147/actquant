# One factual error: `stop_if` ends the trial with certainty before any arm is scored

What the selection rests on: verdict scoring may start only when the packed path passes codec-oracle parity and "reaches ≥6,000 generated tok/s per RTX PRO 6000".

What the records say:
1. `experiments/E-0163/results/probes/p2.md`, line 130: "6,000 tok/s per RTX PRO 6000 (plan qualification line) is not reached in any whole-run figure; the best is G7 at B=512, 5,238 whole / 5,367 after warm-up." The selection itself cites 4,562 tok/s for DB7. So the stop condition is already met on recorded numbers and no GPU-hour of this trial could change that: nothing in `arms` alters the engine.
2. `process/plans/1219-1822-G_80/plan.md` (the agreed plan this step serves), `measures`: "Reference-codec results establish scientific evidence only. Equal measured packed peak, oracle equality and ≥6,000 generated tok/s/RTX PRO 6000 remain required for deployment"; `alternative`: "The charter permits reference execution for the first scientific trial." Its S1 cost (about 19 GPU-h for scoring) uses the E-0162 p1 rates.
3. `CHARTER.md` line 94: research iterations run "with fake quantization of KV and state at the packed codec's exact values"; only "measured-runtime-memory claims" need the packed engine. The packed engine with its throughput is deliverable D3 (line 24), apart from D1.

The fact corrected: packed parity and throughput are deployment conditions in the agreed plan and the charter, not conditions for scoring this trial. Remedies, arms, controls, units, margins and the decision rules are not questioned here.
