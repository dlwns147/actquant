# Research review 1221-0345 (1 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-21 03:00.
Reviewers: codex, claude (lab mode: Codex astra and Claude Fable: Gemini sits out).

Answer every finding in ONE decisions.jsonl row on the wake that shows it: {"review": "process/review/1221-0345", "taken": ["F1"], "not": {"F2": "why, with the file"}}: every F id in taken or not. A finding not taken goes to the next review (process/review/open.md, given to its reviewers). An idea (I id) needs no answer.

## F1
- claim: B2, the only own cost that beats HX1017+quad on MATH, has had no follow-up since 21:27 and is absent from RESEARCH.md Now
- evidence: E-0178 report.md:26-33: MATH +6.2 pp [+4.0, +8.4] on 730 items x 2 seeds, Zebra -61.7 pp with 435 of 593 wrong finished answers missing the 'solution' object; E-0179 log ends 01:00 with no B2 step; check_news.txt:2 Now stale
- consequence: the strongest G-80 lead is dropped while side work fills the GPUs; the cost model stays NOT MET
- fix: 0 GPU-h diff of B2 vs HX1017 vs E-0177 d7q widths by layer, then 4-6 frozen hybrid plans (B2 with HX1017 widths restored per layer block) on 546 Zebra + 200 MATH, one seed, to localize the retention heads

## F2
- claim: S4 judged costs on a 16-plan pair-ordering gate already shown not to transfer to DP plans
- evidence: E-0179 log 20:58: C2 ordered 47/63 pairs but its DP plan scored -17.0 pp [-23.0, -10.5]; S4 at 23:05 used the same gate, 4.1 GPU-h; log 00:36: five bundled factors; accerr compare.md:15: 63 pairs share 16 plans
- consequence: C5 46/63 vs C2 49/63 vs Fisher 39/63 cannot choose a cost; the user's G-113 question stays unanswered in accuracy terms
- fix: freeze DP plans from C5 (template + W4 label gradient) and DB7 at 6,998,368 B and score both under quad on 200 MATH + 150 Zebra, about 0.5 GPU-h per arm; retire the 16-plan gate as a selection criterion

## F3
- claim: E-0181's accuracy verdict on R2H is uninterpretable; neither 'reject' nor 'no loss' is supported
- evidence: finding.md:62-65: R2H -3.0 [-8.0, +2.0] and identical-codec control -2.5 [-8.0, +3.0] both fail a rule with -2 / -2.5 pp thresholds at 200 items; check.md:32-36: prefill uses the old codec on 11/200 and 32/730 prompts; finding.md:68: the 730 set is post hoc, MATH only, one seed
- consequence: a kernel that is +9.3 % instead of +63 % is either discarded on noise or adopted without the Zebra format check that sank B2
- fix: fix the prefill codec, then one pre-frozen run of R2H vs quad on 730 MATH + 546 Zebra x 2 seeds reporting 'solution' retention, with a non-inferiority margin no tighter than the measured paired SE allows

## I1 (idea)
- Retention-aware boundary sensitivity: extend B2's per-layer probe from reasoning-token boundaries to answer-segment tokens whose identity the prompt dictates (required keys and format tokens) on non-benchmark structured-output prompts, and price each head by the larger of its reasoning and retention sensitivity times its flat readout error under quad
- test: freeze DP plan B3 at 6,998,368 B and score against HX1017 and B2 on 730 MATH + 546 Zebra, seed 162001; reject if 'solution' retention among finished Zebra answers is below 95 % or the paired MATH lower bound vs HX1017 is not above 0; cost: about 3-5 GPU-h of probes plus about 3 GPU-h of scoring, under an hour of wall time on gs15

