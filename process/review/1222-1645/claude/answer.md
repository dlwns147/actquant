# Research review 1222-1645

## Recommendation

**Score what is already on disk first, then test per-head layout choice (HX queue vs. Q9 deferral) as the first allocation that needs no cross-head price.**

Nothing has run or been read since about 06:10 (`process/check_news.txt`, 16:45 check: "IDLE since 12-22 06:10"). Three outputs that last review's direction was waiting for are finished and unread:

| Output | Finished | State |
|---|---|---|
| E-0187 stage-2 fresh pairs: r13–r20, all 18 jobs of the 634-pair primary | rc 0, last at about 06:07 (`E-0187/jobs.jsonl`, r13 end 1797887252) | `score187fresh.py` never run; no `stage2_fresh.json`; log stops at 05:27 |
| E-0188 r13, bounded-state QERA replay | rc 0 at 05:52 (`E-0188/jobs.jsonl`) | `ana188b` not run |
| E-0188 r11, step-2 smoke A | rc 0 at 05:31 | A main (the four-arm funded sidecar test, about 1.3 GPU-h) never launched |
| E-0187 step 3 validation `val187.json` | 05:20 | Gate failed at 2-bit; "root cause to be found first"; no entry after |

### Step 1: zero GPU, under an hour

1. **Run the frozen combined scorer on the 634 fresh pairs.** This is the Q9 accuracy verdict, the most consequential unread result in the project.
2. **Run `ana188b` on r13.**
3. **Read three fields already in `val187.json`:** `A1_by_width`, `q9_parity.*.drift_Q9_local_vs_own_input`, and `transient`. These say which side of the 2-bit ratio is off (the HX table or the Q9 table) and whether it is input drift.

On point 3, the logged numbers are in tension:

- Per-head agreement is good for both arms: median |log10| error 0.051 for HX and 0.041 for Q9 (`E-0187/log.md` 05:20).
- Yet the 2-bit class ratio is off by 1.9x (table 1.81 vs. measured 0.94 on T; 2.37 vs. 1.20 on S), and 2-bit heads are 421 of 768.
- Both can hold only if the 2-bit heads carry nearly all the per-head error and the all-head median hides it. The gate's A1 is not stratified by width (`code/val187.py:68-74`), so this is likely, but the output file is not on this filesystem and I could not check.

### Step 2: the direction

**The idea.** HX and Q9 occupy the same 8 × 264 B per value head (`E-0187/log.md` 23:36). So the layout is a free per-head choice at exactly 6,997,856 B. Each head can take whichever layout gives it the lower local read error at its own width.

**Why this over width re-allocation (plan HXQ).** A within-head choice needs no currency between heads; HXQ does, and the project has none:

- All five prices failed the frozen exchange test (E-0185 r40).
- The exact DP on p69 reproduces H7, the plan that lost 18 pp to HX1017 (`E-0187/log.md` 04:42; `step3.md` "New fact").
- `step3.md` itself concedes that an allocation-test win in that currency is not accuracy evidence.

**Why now.** The step-3 table says Q9 is locally worse than HX on 2-bit heads (1.81x T, 2.37x S) and much better on wide heads (0.69, 0.44, 0.20, 0.12 at 3, 4, 6, 8 bits). If that is real, uniform Q9 damages the 55 % majority of heads and wins only through the wide ones. A mixed plan should then beat Q9 with no byte moved.

**The test.**

1. From the calibration replay table (r30, already computed), set each head's layout to its argmin over {HX, Q9} at its HX1017 width; add Q3 and Q5 only if byte-identical.
2. Freeze the plan, the count of heads per layout, and the predicted held-out local-error change.
3. If the held-out table predicts under about 5 % aggregate change, stop here with no GPU.
4. Otherwise run EX / HX / Q9 / MIX on the stage-1 forced panel (T40 + S15, same scorer and gain definition as `results/prereg.md`).

This needs a per-head layout mask in `hook187` and about 2–3 GPU-h (my estimate from stage 1's roughly 4.7 GPU-h for six arms). E-0187 has roughly 12 of its 34 GPU-h left by my tally of `jobs.jsonl`.

**This test also answers the gate failure causally.** The frozen reading (`step3.md`, G-V) assigns the 2-bit gap to input drift, since both own-input parities pass (R0 A1 0.002, Q9 7e-5). MIX settles it by intervention:

- **MIX beats Q9 in both strata:** the local table governs. It is the first prospective, equal-byte allocation result of the project's own, and the law work (swamping vs. PACE decay) gets a concrete target: predict each head's layout from calibration statistics. MIX joins fresh free generation as an arm.
- **MIX ≈ Q9 or worse:** 2-bit heads gain from Q9 through other heads' cleaner inputs, not locally. Local per-head tables are then unusable for any allocation, HXQ included. Cross-head propagation is modelled before more law fitting; laws187 and HXQ are dropped.

### How the Q9 verdict changes this

- **PASS:** Q9 is the platform. Run MIX next, then GGA+PW at an exact byte match.
- **INCONCLUSIVE** (plausible: half-width about 3.2 pp at 634 pairs): read the cap / finished-wrong split. Run MIX on the forced panel anyway, as it is the candidate stronger arm. Generate more fresh Zebra (the generator is proven byte-reproducible, `E-0187/log.md` 03:35) only if the point estimate is at least 2 pp.
- **LOSS:** forced KL halved without an accuracy gain. Stop all KL-screened allocation work, MIX included. The KL-to-accuracy link becomes the subject (E-0185 r41: half the headroom is caps, half finished-wrong).

### Against the alternatives

- **Continuing as chosen** (find the 2-bit root cause, then laws → HXQ) is blocked by its own frozen gate, and it ends in a plan priced in the p69 currency that accuracy contradicted. MIX reuses the same table and reaches a decision in one forced panel.
- **E-0188 funded sidecar** (step-2 A) is the strongest alternative. It is built, smoke-passed, and costs about 1.3 GPU-h, so launch it alongside; it does not compete for attention. I rank it second for two reasons: its donor plan DPR narrows 162 heads using p69 (the same weak currency), and its own prediction is SELECTIVE or INCONCLUSIVE (`E-0188/log.md` 05:19). The best bounded arm so far, SC8c, recovers 0.31 / 0.30 of F unfunded (04:55).
- **Outside the project:** PACE rounds once every eight generated tokens and keeps long-retention heads at 8 bits ([arXiv 2610.29545](https://arxiv.org/abs/2610.29545)). Its abstract mentions only 4- and 8-bit settings and no link between period and width. I opened only the abstract page, so "no per-head period in PACE" is unverified against the full text. A per-head layout rule driven by a width-dependent deferral penalty at 2 bits would therefore be a distinct claim, if MIX holds.

## Progress

**Last six hours (about 10:45–16:45): none.** No run, no notebook line, no scoring.

**The window before that (03:51–06:10) executed last review's choice well:**

- **Gate failure diagnosed correctly.** r10's parity failure was a gate-design artefact; r11's tied-input rows proved it, and it showed the incumbent drifts more than Q9 under free inputs (median 0.37–0.39 vs. 0.15).
- **B1 resolved.** The combined 634-pair scorer was built and tested 37/37 (04:03).
- **Fresh stage 2 generated.** All 18 jobs landed.
- **Width × period table built.** Recorder and replay cost about 0.4 GPU-h for the replay itself (r21, r30, r31).
- **E-0188 stage 1 scored.** Write-time Ω̄-QERA matches the oracle (0.89 / 0.85 of F) but assumes a dense correction state. H2 and H3 are dead by their frozen rules, and correction along the current query is harmful.

**What last direction's test established, left open, or never tested:**

- **Established:** within-head tables are cheap, and replay arithmetic is exact on own inputs.
- **Left open:** the Q9 accuracy verdict (data complete, unscored), and the cause of the 2-bit gap.
- **Never tested:** the law comparison, the plan-level rerun, and HXQ. G-L was correctly withheld after G-V failed. The plan-level rerun (G-P) was frozen as "reported regardless of G-L" but was not run either.

**Over three days:**

- Codec and allocation both matter by tens of points: quad +11.6 MATH, Eq. 8 + quad +39.0 over GGA+PW at 7 MB (E-0173, E-0177).
- Every one of the project's own prices failed prospectively (E-0183 B2T, E-0182 plan D, E-0185 r40).
- Q9 is the only equal-byte gain of its own design, and its accuracy answer has been sitting on disk for about ten hours.

## Root cause

This period's stall is operational, not scientific: the coordinator stopped after 05:27 while jobs were in flight, and nothing picked up the finished outputs. The idea-to-test chain worked: Q9 went from idea to gated accuracy data in under seven hours.

The standing scientific weak link is unchanged: there is no trustworthy currency between heads. That is why I recommend a test that does not need one.

## Uncertainties

- I could not read `val187.json`, the stage-2 outputs, or the replay tables; they are on gs14 or `/data-store1`. The 2-bit reasoning rests on the 05:20 log line.
- MIX's implementation cost in `hook187` and its GPU cost are my estimates.
- I did not confirm that Q3 and Q5 are byte-identical layouts.
- The remaining E-0187 budget of about 12 GPU-h is my tally, not a ledger figure.

```review
direction: {next: "Now, zero GPU: run score187fresh.py on the 634 landed fresh pairs (Q9 accuracy verdict), ana188b on E-0188 r13, and read A1_by_width / drift_Q9 / transient in val187.json. Then build plan MIX: each head takes the layout (HX PW queue or Q9 deferral; same 8x264 B) with the lower calibration-table local read error at its HX1017 width; freeze plan and forecast; run EX/HX/Q9/MIX on the forced panel T40+S15. Launch the built E-0188 step-2 A main alongside.", why: "The project has been idle since 06:10 with its decisive accuracy data unscored. Layout choice is free in bytes and needs no cross-head currency, the one thing every own price has failed on (p69 DP reproduces H7, -18 pp); the step-3 table says Q9 is locally 1.8-2.4x worse than HX on the 421 two-bit heads, so a mixed plan should beat uniform Q9, and the same run decides causally whether the failed validation gate is input drift.", evidence: "process/check_news.txt 16:45 (IDLE since 06:10); E-0187/jobs.jsonl r13-r20 rc 0, last end 1797887252 (~06:07), no stage2_fresh.json; E-0187/log.md 05:20 (G-V fail only A3 at 2 bit: table 1.81 vs measured 0.94 T, 2.37 vs 1.20 S; parity R0 0.002, Q9 7e-5), 23:36 (Q slot 264 B = PW slot, total 6,997,856 B), 04:42 (DP on p69 = H7 up to 3 heads); E-0185 r40 (all five prices fail); E-0188/jobs.jsonl r11 05:31, r13 05:52 unscored; code/val187.py:68-74 (A1 not width-stratified)", test: "Forced-window KL gain of MIX vs Q9 (and vs HX) on T40+S15 with the stage-1 frozen scorer, forecast frozen from the calibration table and checked on the held-out table first (skip GPU if predicted aggregate change < ~5 %)", cost: "scoring: CPU minutes; MIX: hook187 per-head mask + ~2-3 GPU-h (estimate; ~12 of 34 GPU-h left in E-0187); E-0188 A main ~1.3 GPU-h", decide: "if MIX beats Q9 in both strata then the local table governs: MIX becomes a fresh free-generation arm and the law work targets predicting each head's layout; otherwise local per-head tables are unusable for allocation: drop laws187/HXQ and model cross-head propagation first. Independently: Q9 PASS -> Q9 is the platform, then GGA+PW exact-byte control; INCONCLUSIVE -> cap/finished-wrong split, more fresh Zebra only if point >= 2 pp; LOSS -> stop KL-screened allocation work (MIX included) and study the KL-to-accuracy link."}
blockers: []
```

Sources:
- [PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States (arXiv 2610.29545)](https://arxiv.org/abs/2610.29545)
