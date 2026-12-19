# E-0162 p1 — which MATH and ZebraLogic items are still fresh, and what contest size they allow
Plan step: 1219-1144-G_80 S1
Open items: process/readings/E-0159-p1/reading.md `does_not_show`: 2,178 MATH strata items, 2,148 used and 1,078 unused do not add up, and no unused ZebraLogic grid of 4-6 was found -> decides whether a precise two-task contest at 7 MB exists inside 64 GPU-h
Advances: G-80 state cost model — test (size and items of the 7 MB contest)
Grounding: none — a count over our own files
Analysis: experiments/E-0159/results/data/audit/audit159.json and its code/audit159.py mix universes: sets that only list items, rows that scored an arm, and the E-0118 screen (4,220 rows) that only measured answer length of one model. What matters for a verdict is whether an item was used to CHOOSE a plan, a width, a threshold or a setting that enters the contest (DB7, HX1017, a, b, c, d, the GGA+PW rule); an item that was only scored in a verdict, or only screened for length, is a different class. The two classes were never separated.
Derivation: none — no model is tested
Feeds: D1 state cost model — the verdict items of the 7 MB contest
Stop if: the classes cannot be told apart from the files for more than 10 % of the items -> report which files are ambiguous.
Executor: sonnet.

Where: CPU only, on this login node (at most 2 processes, 4 GB) and, for files that exist only there, gs15 through `ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15`. Write only in experiments/E-0162. No download. Never sacct, scontrol write batch_script, pkill -f, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN, print no environment variables; kill only exact PIDs you started.

Work:
 1. MATH: one table per item id with the universe named (the strata file, the full dataset file), and flags: used to choose (which experiment, which choice), scored only, screened for length only, never touched. Use the prereg, report and probe files to say what each scoring run decided; HX1017 and HG7 were chosen on MATH dev items (E-0128 p69-p73). Give the counts and show that they add up. Explain the 2,178 / 2,148 / 1,078.
 2. ZebraLogic: the same for all 1,000 puzzles, by grid size. Was any ZebraLogic item ever used to choose one of the seven plans? Counts per grid of never touched, scored only, used to choose.
 3. Two candidate item sets for the contest: (A) never touched by anything but a length screen, (B) also items scored in a verdict but never used to choose one of the seven plans. Sizes, length bins, and for ZebraLogic the grid mix beside the 120 items of E-0156 with their fp32 and DB7 accuracy by grid (experiments/E-0156/results, gs15 /SSD/actquant_rloop/E-0156/acc156, acc156p2), so that room above DB7 is known.
 4. Contest size: with the variance estimates of E-0159 p1 section 5 (both proxies) choose MATH and ZebraLogic sizes SEPARATELY (items, seeds) for seven arms, simultaneous over the planned comparisons; give half-width, power at a-b +4 and c-HX1017 +3 (MATH), detectable difference on ZebraLogic, and GPU-h from measured times, for set A and for set B, within 64 GPU-h with RULER-hard included (0.96 GPU-h). Also the sizes when only a, b, DB7 and the rule are scored (four arms). Say which designs fit under the higher variance proxy.
What follows (fixed by the plan): an affordable design with defensible items -> qualification goes on for the 7 MB contest; none -> only the published comparison, or a new plan.
Budget: 0 GPU-h. Make each script finish in about a minute. Write results/probes/p1.md (English, answer first, every count with its file), the item lists as json, and one section in report.md. Do not commit.
