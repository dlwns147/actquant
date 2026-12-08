# rloop — research status

iteration 137 · GPU 60.7/1500 h · API $281.57 · updated 2026-12-04 18:49
Model usage · last 5 h: Claude 66 calls · ≈$100.39 · 55.14M tok | Codex 33 calls (6.2-sol 29 · 6.2-astra 2 · 6-luna 2) · 2.16M fresh of 24.08M tok
Codex plan window 43% used · +0.9%/h · full at 2026-12-07 06:34 (before the reset!) · resets 2026-12-10 16:30 (account-wide)

1 more note(s) need no action (see [history/records.md](history/records.md)).

## Running now

- **E-0035** Skipped-position calibration transfer · T19
- **E-0038** Dependency-guided placements versus matched placements · T13

## Strongest ideas so far

Ranked by evidence: supported by an audited experiment first, then an engine PROMOTE verdict; newest first.

- **C-0142 Current search has no per-head value screen** — ✓ supported · review.md, E-0042<br><sub>No non-knapsack search run in this project applies a per-head value-error screen that excludes an admissible value-cache setting, so independent-head pricing cannot have changed any past allocation choice.</sub>

## This week

61 proposed · 2 supported · 6 killed or refuted · 30 parked · 32 experiments finished — [history/decisions.md](history/decisions.md)
Idea stage: research gaps 4/13 · solutions 4 · reviews 22 (accept 31, rebut 0) · audits passed 22/30

- 12-04 18:49 ▶ ran **E-0028** E-T15a: Packing-swap reversal screen for one allocation pair — audit ✓ · Destination-aware donors, 100 items: exposure ratio 1.139 (needed >2; first ten 1.136); exact match key_rich …
- 12-04 18:49 ■ HOLD **E-0028** E-T15a: Packing-swap reversal screen for one allocation pair — between win and kill, or a row without data: reversal_S_lower95 key_lean vs key_rich = -25.99 (> 10.0: not met) …
- 12-04 18:18 ▶ ran **E-0032** Long-context passage-order ranking against measured prose divergence — audit ✓ · Reported crash (__file__ NameError in diagnostic job c6ce97) was already fixed and rerun (job 35a886 rc 0) …
- 12-04 18:18 ■ HOLD **E-0032** Long-context passage-order ranking against measured prose divergence — between win and kill, or a row without data: pooled_concordance_gain passage_order vs measured_J = -0.02174 (> 0.05 …

## Research threads

- **T13** What limits fixed-cost joint compression search — A analyze results<br><sub>Nothing about the result changed. The reported crash came from the engine's first automatic try of the one-item command, which ran before the script existed. …</sub>
- **T16** Search-METHOD gap (efficiency): 162/200 stage-2 batches impr — A analyze results · C-0126 Pooled allocation coverage improves gain recovery (not tested yet)<br><sub>Nothing new was measured. E-0041 (one-edit repair from the next larger memory cap) still has 0 matched pairs in 798 round-and-cap slots. This round fixed only …</sub>
- **T15** Shared key scales and allocation ranking — A analyze results · C-0113 Key packing reverses allocation order (not tested yet)<br><sub>E-0028 (packing-swap reversal screen) was rerun with the keys to move chosen specifically to widen the answer block's key range. The best widening this …</sub>
- **T18** Pruning-axis coupling gap: ThinK channel pruning and K/V qua — A analyze results · C-0123 Pruning deletes rotated K-quantization noise (not tested yet)<br><sub>Nothing new was measured. The crash in this fix round is an old failure that has already been resolved.</sub>
- **T19** Length-transfer gap: the procedure must hold for every lengt — A analyze results · C-0122 Skipped positions improve length-transfer ranking (not tested yet)<br><sub>The input checker now accepts the host paths for the replacement of E-0033 (the skipped-position calibration test), and the automatic smoke command has code it …</sub>
- **T17** Search-METRIC gap (decision level): every fidelity-to-FP16 r — A analyze results · C-0121 Passage-order evidence predicts allocation rank (not tested yet)<br><sub>Nothing new. The reported crash was in a diagnostic script from the previous round and had already been fixed and rerun successfully.</sub>
- Reconcile shuffle experiment audit status — <br><sub>The draft’s four questions narrowed to one research gap about shared cache values, plus checks that belong to existing work.</sub>

_Waiting: Verify verdict cache commit boundary; Trace decisive value-cache migration; Trace wrong-record suffixes in lookup outputs; Inventory upgrade-compatible allocation pairs; Classify stored answer failures; Grid comparator exceeds memory cap_

Full thread cards: [history/threads.md](history/threads.md)

## Experiment queue

Empty — the idea engine has not queued an experiment yet.

## How we got here

- [Chapter 28: Iterations 136–136](history/chapters.md#chapter-28) · iterations 136–136
- [Chapter 27: Iterations 131–135](history/chapters.md#chapter-27) · iterations 131–135
- [Chapter 26: Iterations 126–130](history/chapters.md#chapter-26) · iterations 126–130
- _…and 25 earlier chapters_

## Where to look

| To see | Open |
|---|---|
| what was proposed, supported, killed or parked, by date | [history/decisions.md](history/decisions.md) |
| every thread in full (gap → hypothesis → test → PoC) | [history/threads.md](history/threads.md) |
| the research so far, in plain language | [RESEARCH.md](RESEARCH.md) |
| how ideas connect, hypothesis board | [history/ideas.md](history/ideas.md) |
| iteration by iteration, with briefs | [history/chapters.md](history/chapters.md) |
| experiments, every claim, graveyard, escalations | [history/records.md](history/records.md) |
| the whole flow: thread cards, idea graphs, both models' documents side by side | `python -m rloop report --open` → `process/report.html` (local file, not on GitHub) |
| the same in the terminal | `python -m rloop status` · `flow` · `history` · `show N` |
