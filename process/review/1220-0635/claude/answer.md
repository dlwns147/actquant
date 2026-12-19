# Research review 1220-0635 (Claude): items 1, 6 and 3

## 1. Research

**The question now.** The user wants a mathematical cost model for mixed-precision state quantization. It should rank equal-byte plans better than the published state models (GGA+PW, PACE, STEP), and it should be checked by how well it predicts (G-80, G-81, G-85, G-94 in `process/goal_sources.md`). RESEARCH.md:7 names the missing link: "a benchmark-free price that picks other widths than Eq. 8 … and wins on accuracy". That link has been stuck since G-80 (12-18 04:1x), and RESEARCH.md:6 records "Cycles completed: 0".

**Why it is stuck.** The measurements show that accuracy here mostly measures whether an answer finishes before the 16,384-token cap:
- On MATH, answers that finish are right 96.3–97.5 % of the time in every arm (`process/readings/E-0168-p4/results/extra.md:19`).
- The share of answers that hit the cap ranges from 42 % to 74 % (`reading.md:25`).
- The whole +27.8 pp of DB7 over G7 sits in capped items (capped diff −28.9, `extra.md:5`).

The work keeps pricing teacher-forced divergence (Eq. 8, JSD, replay), and that is not the quantity that moves the score.

Plans near DB7 differ by at most +2.53 pp (the sham), with an SE of about 1 pp. By contrast, fp32 state beats the 7 MB state by +29.9 pt (E-0142, quoted in `process/derivations/stc1/task.md:3`). The contests chase about 2 pp while a 30 pp gap is left alone.

**Is the running test any good? E-0169's go line could not be met, even on its own authors' forecasts.**
- To advance, a remedy needs at least +4 pp MATH over the sham, i.e. ≥ 59.75 %.
- A1 was forecast at 55.3 % and B1 at 59 % (`process/ideas/1219-1822-G_80-S1-2/select.md:21,25`).
- The design's power at +4 pp is 67 % (`select.md:17`).
- The trivial forecast, "no change", came true: A1's selector tied DB7, RS and HX1017 at exactly 869 of 1,024 missing exits. The Eq. 8 tie-break then made A1 = DB7, so A1 − DB7 is 0 by construction (`experiments/E-0169/results/probes/p4.md:6-7,22`). That selector stage cost about 19 GPU-h (`report.md:16`).
- With 85 % of continuations never exiting, the statistic had no room to separate plans. Nobody estimated its resolution before spending.

**E-0170 (dither) is a codec test, not the cost model the user asked for.** DEC-1220-e says so itself. The results so far:
- In replay it cut state error by 22–30 %, but only 10–14 % without the 20 worst heads.
- A lower state error has not meant higher accuracy before (`E-0170/results/lock/RESULT.md:22`).
- It slows decoding: 3,648 → 2,768 tok/s (−24 %), and the state kernels go from 21.0 to 29.6 ms per step (+41 %) (`E-0170/report.md:4`).

**A result nobody follows.** A random promotion sham beat the incumbent: sham − DB7 = +2.53 ± 1.02 MATH (`reading.md:12`). That says the Eq. 8 DP is not at a local optimum. It also says the ordering among plans near DB7 sits about at the noise level. E-0169 re-scores the sham on fresh items, which is good, but no plan asks why promotions to width 4 help.

**What I would do next.** Make the replan's math target a model of P(finish): the hazard of emitting the end token as a function of each head's state error. The E-0168 reading already proposes this as a first-passage derivation (`reading.md:27`). Check its predictions against the rows already on file (5 plans in E-0168 plus 5 in E-0169, with cap outcomes) before spending GPU time on any new contest. Also require every trial's forecast to clear its own advance line.

**New idea: re-prefill refresh of the state.**
- **What.** Every R generated tokens, rebuild the recurrent state by re-prefilling the prompt plus the text generated so far through the full-precision chunk path, then encode it once. Between refreshes the codec stays the same.
- **Bytes and cost.** The extra bytes are zero, because token ids are already resident. The cost is compute (an extra prefill).
- **Why the numbers make it plausible.**
  - The per-token re-encode error grows over time: 0.316 → 0.568 relative error from step 63 to 511 (`RESULT.md:6`).
  - The carry cut error by 27 % at step 63 but only 8 % at step 511 (DEC-1220-a).
  - Claude's own analysis counts about 2,000 re-encodes over 16K tokens (`claude_1.md:56`).
  - arXiv:2612.07603 reports that a single restoration error contracts while repeated writeback piles up error (`cak1/earlier/literature_batch.md:25`).
- **Not already on file.** The nearest record, stc1, refreshes from a higher-precision copy, which costs bytes.
- **Implementation.** The engine already prefills whole prompts and encodes at the prompt's end (`E-0168/report.md:18`). The refresh is therefore just "stop and resubmit the text so far".
- **Smallest test.** 200 non-verdict MATH items × 2 seeds, comparing DB7 with DB7 plus a refresh at R = 2048. The idea is wrong if the cap share falls by less than a third of the gap between DB7 and fp32 state.
- **Cost.** About 3 GPU-h, plus a measured tok/s overhead.

## 6. Validity and the user

- **The user's request is still unanswered.** G-82 ("실험에 의존하지 말고 … 수학적 모델링에 집중", stop relying on experiments and focus on mathematical modelling) and G-94 ("왜 모델링안하냐고", why aren't you doing the modelling?) ask for the modelling itself. The running work is an empirical selector plus a codec; neither is a cost model.
- **E-0170 against the hardware condition.** G-97 allows codec changes only if they are hardware-friendly. A dither "win" at −24 % tok/s would break that condition unless the slowdown is reported next to the accuracy. The user never gave a number for "hardware-friendly", so that should be asked rather than assumed.
- **Credit for A1.** E-0169's A1 must not be credited or blamed: the selector was never tested apart from DB7.
- **Engine change between experiments.** E-0168's numbers come from whole-prompt prefill, while E-0169 uses the 128-token chunk path. Comparisons across the two experiments mix engines.

## 3. Models and roles

- **Codex as reader:** the strongest product on file. The E-0168 reading separated the post-hoc contrasts, wrote out the P(finish) × P(correct | finish) identity, and stated what the data do not show.
- **Codex as author (A1):** proposed a selector without estimating whether it could resolve anything, and it ended in a three-way tie.
- **Claude as PI and author (B1):** the carry failed its frozen gate (44.6 % < 50 %) and would have added +52 % to step time. The frozen gate worked and saved kernel work. The PI's one-minute check that it ran outside a plan (DEC-1220-d) caught Gemini's diverging Weyl rule (error up to 2e8) cheaply.
- **Gemini:** contributed the only codec idea new to the records, but it did not work as given and needed repair.
- **Do the voices differ?** Not much where it counted. The selection chose both remedies and excluded nothing (`select.md:5`), even though both were forecast below the advance line. PI and Codex then "agree (blind)" on DEC-1220-e. The gate agreed by default.

```review
findings:
  - {claim: "Idea-cycle trials are locked with go lines their own forecasts cannot reach, so the cycle cannot produce an advance", evidence: "process/ideas/1219-1822-G_80-S1-2/select.md:21,25: advance needs >= sham+4 = 59.75 MATH; forecasts A1 55.3, B1 59; select.md:17 power 67 % at +4; E-0169 p4.md:6-7 A1 tied at 869/1024 -> A1 = DB7, about 19 GPU-h of selector work (report.md:16)", consequence: "each replan round spends ~50 GPU-h on contests among near-DB7 plans whose spread (<= 2.5 pp, SE ~1) the design cannot resolve", fix: "the gate rejects any arm whose frozen forecast does not clear its own advance line, or whose selector statistic has no estimated resolution", now: false}
  - {claim: "The score being optimised is termination, but the cost-model target still prices teacher-forced divergence; the user's modelling request (G-82, G-94) stays unanswered while empirical selectors and codecs run", evidence: "readings/E-0168-p4/results/extra.md:5,19: conditional correctness 96.3-97.5 % in all arms, DB7-G7 +27.8 all in capped items (-28.9); reading.md:25 caps 42-74 %; DEC-1220-e: 'a win is a codec gain, not the cost model'", consequence: "another round of Eq. 8 / JSD / replay variants that order plans by a quantity the benchmark does not score", fix: "the replan's math target becomes a finish-probability (end-token hazard) model, checked first on the 10 plans' cap outcomes already on file", now: false}
  - {claim: "E-0170's dither costs about a quarter of throughput, so a win would break G-97's hardware-friendly condition unless reported with it", evidence: "E-0170/report.md:4: 3,648 -> 2,768 tok/s (-24 %), state kernels 21.0 -> 29.6 ms (+41 %); goal_sources G-97: user gave no number", consequence: "an accuracy gain gets credited as a hardware-friendly codec when it moves further from the 6k tok/s bar", fix: "report accuracy next to the tok/s ratio in the E-0170 reading and ask the user for the allowed slowdown", now: false}
idea: {text: "Re-prefill refresh: every R tokens rebuild the GDN state by re-prefilling prompt plus text so far through the full-precision path and encode it once; zero extra bytes, compute only. Replaces ~2,000 accumulated re-encodes with one restoration error", test: "200 non-verdict MATH items x 2 seeds, DB7 vs DB7 + refresh at R = 2048 by stop-and-resubmit in the existing whole-prompt-prefill engine; the idea is wrong if the cap share falls by less than 1/3 of the DB7 vs fp32-state gap; report the tok/s overhead", cost: "about 3 GPU-h, no new kernel"}
```
