# Research review 1221-0345 (Claude seat): last six hours in the context of three days

Scope note: `assigned.md` lists item numbers from the other review prompt, and this lab prompt defines no items, so I answered the whole brief. There is no `input.md` in my folder, so the block has no `inputs` field. I ran nothing and wrote nothing.

## Conclusions

**Is research too slow? Partly, but compute and test speed are no longer the cause.** A two-arm confirmation (730 MATH + 546 Zebra, two seeds) finished in 30 minutes on eight gs15 GPUs (E-0178 report, 20:57 to 21:27). The slowness is in what gets tested:

- **21:30 to 03:45:** the goal line (the G-80 width cost model) got one result, S4, a 16-plan ordering table (E-0179 log, 23:05).
- **GPU use from about 01:00:** two user-requested dither side tasks, E-0180 on GPU 0 and E-0181 on GPU 1; no other launch is on file.
- **Main-line next step:** agreed at 01:00 (consult 1221-0050-accerr, about 3 GPU-h) and still not launched at 03:45; the E-0179 log ends at 01:00.

**Are there too few good ideas? No: a good one was found and then left unattended.** B2 (flat readout error × per-layer boundary sensitivity) is the first cost of the project's own to beat HX1017+quad at equal bytes:

| Set | B2 vs HX1017 | Source |
|---|---|---|
| MATH PoC, 200 items | +7.0 pp [+2.0, +12.0] | E-0178 report:17 |
| MATH confirmation, 730 disjoint items, 2 seeds | +6.2 pp [+4.0, +8.4] | E-0178 report:26 |
| ZebraLogic, 546 items, 2 seeds | −61.7 pp | E-0178 report:27 |

The Zebra failure has a specific cause read from the outputs: 435 of 593 wrong finished answers drop the required "solution" object (report:28). The report states the lesson itself: the cost "needs a prompt-retention term" (report:30-32). Nothing in the following six hours tests that. Of the three causes you asked me to separate, this is "good idea available, not chosen". The S4 work adds a second cause, "test uninformative".

**Strongest idea available versus strongest pursued.** Available at 21:30 was B2 plus a retention term, with a confirmed +6.2 pp MATH signal and a named, checkable defect. Pursued were a re-measurement of Eq. 8-type costs on a gate already shown not to transfer, and two codec side tasks that the goal card itself classes as side work (goal_card:5).

## Link by link

**Evidence → gap.** The gap was recognised correctly: B2's sensitivity came from reasoning-token boundaries on reasoning traces, so it cannot see heads that hold prompt instructions. A second pointer went unused: DB7+quad at 7 MB also lost Zebra finished accuracy, 98.3 → 84.7 (E-0177 report:10; flagged "check next" at E-0178 report:33). Two independent plans showing the same symptom is a cheap way to find the heads responsible. I found no record that the check was done.

**Gap → hypothesis.** "Retention heads were starved" fits, but two rivals are open:
- B2 has 539 two-bit heads against HX1017's 421 (report:20), so retention loss could be a quad-at-2-bit effect in particular layers rather than a width-price error.
- The E-0181 check found prefill and decode can use different codecs on multi-chunk prompts (check.md:32-36). Zebra prompts are long, so handoff effects deserve a look in any Zebra-specific failure.

A layer-block hybrid, B2 widths with HX1017 widths restored block by block, would separate these.

**Hypothesis → ideas.** The consult at 01:00 did produce the right kind of test: about six frozen equal-byte plans around HX1017+quad, JSON-structure prompts, missing exit and structure loss both counted, plus an additivity arm (accerr compare.md:9-12). That is a new truth set, not the B2 repair. The direct repair, B2's own probe extended to answer-segment format tokens, is not written down anywhere I read.

**Selection → test → learning.**

- **S4 (E-0179, 4.1 GPU-h).** It was scored on the 16-plan pair-ordering gate two hours after that gate failed to transfer. C2 ordered 47/63 pairs, yet its DP plan scored −17.0 pp [−23.0, −10.5] (E-0179 log, 20:58). The 63 pairs come from 16 plans and are not independent (accerr compare.md:15). Five factors changed together, so the 25 → 46 gain is unattributed (log, 00:36). The question "is Eq. 8 weak or measured on the wrong data" had a direct test: DP over C5 at 6,998,368 B scored on accuracy, at 0.5 GPU-h per PoC arm (E-0178 report:6). What was learned is thin.
- **E-0180 (2.5 GPU-h).** The outcome was known before the PoC ran. E-0170's replay had already shown subtractive Weyl diverging (plan:6), and E-0180's own preflight showed error of 1e12 at t=511 (finding:21). The 8-line accuracy PoC confirmed a collapse the replay had already established. Useful by-products: the quad rerun is token-identical to E-0178's rows (200/200), and batch composition alone moves tokens from about token 45-70 (finding:53-54). The capture-level sign-flip test is still owed (finding:58).
- **E-0181.** The kernel result is solid: R2H is +9.3 % over rtn against quad's +63 %, recomputed by the check. The accuracy verdict is not interpretable either way:
  - The frozen rule (reject if point < −2 pp or lower bound < −2.5 pp) was applied to 200 items with a CI half-width near 5 pp. An identical-codec control also "rejects" at −2.5 [−8.0, +3.0] (finding:64-65). This was foreseeable: E-0178 report:6 says a 200-item PoC "resolves ~10 pp differences only".
  - The post-hoc 730-item set reads +2.9 [−0.1, +5.9]. It is MATH only, one seed, no Zebra, and Zebra is where B2 and d7q failed.
  - Prefill still uses the old hashed codec for 11/200 and 32/730 prompts (check.md:36).

**Diverse viewpoints.** The blind PI/Codex consults earn their cost. Codex caught the bundled factors in S4, the V7 miscoding, the unidentifiable G×H regression, and the prefill mismatch. The dither literature consult bounded the novelty claim correctly. What is missing is someone asking "what is the next step for the best lead", because each user message opened a new investigation (G-110 to G-113, then two dither requests in ten hours).

**Trustworthy knowledge gained.**

- Six hours: R2H kernel speed; subtractive linear-phase dither diverges; a 200-item one-seed PoC has a noise floor near ±5 pp even for an identical codec.
- Three days:
  - DP over Eq. 8 beats the native published controls at matched caps (E-0177).
  - Quad is the strongest codec tested.
  - Replay-error magnitude alone is useless as a cost (B1 −57 pp, flat 38/63).
  - Per-layer boundary sensitivity carries real MATH signal.
  - A cost blind to prompt retention can destroy structured output.

## First avoidable weak links

1. **21:27, after the B2 confirmation.** The lesson was written and no step was attached to it. RESEARCH.md "Now" still shows "Running 12:4x" and does not carry B2's result (check_news.txt:2 flags the stale section). The better alternative was a 0 GPU-h width diff of B2 vs HX1017 vs d7q by layer, then four to six hybrid plans on Zebra, minutes each on the idle GPUs. That would have given a localized retention term by about 23:00.
2. **22:13, S4 scoring choice.** The dead 16-plan gate was kept as the truth. Freezing DP plans from C5 and CF and running the PoC would have answered the user's G-113 question in accuracy terms the same evening.
3. **01:05, E-0181 frozen rule.** Thresholds sat inside the noise. Sizing the accuracy gate to 730 MATH + 546 Zebra from the start (about 30 minutes on idle GPUs) would have produced a usable verdict.

## Material uncertainties

- I did not read the E-0178 probe files or B2 code. "Retention heads" is the report's reading from outputs, not a causal result.
- I infer that GPUs 2-7 were idle from the absence of launches in the E-0179 log and status.txt, not from a GPU log.
- The decisions.jsonl rows I could match stop at DEC-1220-h (06:50). Later decisions are referenced in RESEARCH.md, but I did not find them.
- Open finding 1220-0840 F5 (one-sided t=0 rounding) may now reach quad too: the dither literature consult notes quad's d_0 = −1/2 for all elements (ditherlit compare.md:8). I did not verify this in code.

```review
findings:
  - {claim: "B2, the only own cost that beats HX1017+quad on MATH, has had no follow-up since 21:27 and is absent from RESEARCH.md Now", evidence: "E-0178 report.md:26-33: MATH +6.2 pp [+4.0, +8.4] on 730 items x 2 seeds, Zebra -61.7 pp with 435 of 593 wrong finished answers missing the 'solution' object; E-0179 log ends 01:00 with no B2 step; check_news.txt:2 Now stale", consequence: "the strongest G-80 lead is dropped while side work fills the GPUs; the cost model stays NOT MET", fix: "0 GPU-h diff of B2 vs HX1017 vs E-0177 d7q widths by layer, then 4-6 frozen hybrid plans (B2 with HX1017 widths restored per layer block) on 546 Zebra + 200 MATH, one seed, to localize the retention heads", now: false}
  - {claim: "S4 judged costs on a 16-plan pair-ordering gate already shown not to transfer to DP plans", evidence: "E-0179 log 20:58: C2 ordered 47/63 pairs but its DP plan scored -17.0 pp [-23.0, -10.5]; S4 at 23:05 used the same gate, 4.1 GPU-h; log 00:36: five bundled factors; accerr compare.md:15: 63 pairs share 16 plans", consequence: "C5 46/63 vs C2 49/63 vs Fisher 39/63 cannot choose a cost; the user's G-113 question stays unanswered in accuracy terms", fix: "freeze DP plans from C5 (template + W4 label gradient) and DB7 at 6,998,368 B and score both under quad on 200 MATH + 150 Zebra, about 0.5 GPU-h per arm; retire the 16-plan gate as a selection criterion", now: false}
  - {claim: "E-0181's accuracy verdict on R2H is uninterpretable; neither 'reject' nor 'no loss' is supported", evidence: "finding.md:62-65: R2H -3.0 [-8.0, +2.0] and identical-codec control -2.5 [-8.0, +3.0] both fail a rule with -2 / -2.5 pp thresholds at 200 items; check.md:32-36: prefill uses the old codec on 11/200 and 32/730 prompts; finding.md:68: the 730 set is post hoc, MATH only, one seed", consequence: "a kernel that is +9.3 % instead of +63 % is either discarded on noise or adopted without the Zebra format check that sank B2", fix: "fix the prefill codec, then one pre-frozen run of R2H vs quad on 730 MATH + 546 Zebra x 2 seeds reporting 'solution' retention, with a non-inferiority margin no tighter than the measured paired SE allows", now: false}
  - {claim: "Accuracy gates at 200 items and one seed are sized below their own noise floor", evidence: "E-0181 finding.md:64: an identical codec differs by 2.5 pp with 12/17 discordant items and only 22 of 200 generations keep their length; E-0178 report.md:6: PoC 'resolves ~10 pp differences only'; a 1,276-item x 2-seed two-arm run took 30 min on 8 GPUs (report.md:23-25)", consequence: "frozen rules return verdicts that controls contradict, and a post-hoc extension is then needed", fix: "use the 200-item PoC only for effects of 10 pp or more; for any margin under 5 pp go straight to the 730 + 546 two-seed panel", now: false}
  - {claim: "E-0180's accuracy PoC could not change the answer its replay preflight had already given", evidence: "E-0180 plan.md:6: E-0170 replay already diverged (684 at t=255); finding.md:21: weylsd relative error 1.3e12 at t=511 before the PoC; 8 PoC lines, about 2.5 GPU-h", consequence: "side requests take a GPU and PI attention for foregone results while the capture-level sign-flip test stays owed", fix: "for a side request, stop at the replay gate when it fails by orders of magnitude and report that; run the owed sign-flip (alpha vs -alpha) replay instead", now: false}
idea: {text: "Retention-aware boundary sensitivity: extend B2's per-layer probe from reasoning-token boundaries to answer-segment tokens whose identity the prompt dictates (required keys and format tokens) on non-benchmark structured-output prompts, and price each head by the larger of its reasoning and retention sensitivity times its flat readout error under quad", test: "freeze DP plan B3 at 6,998,368 B and score against HX1017 and B2 on 730 MATH + 546 Zebra, seed 162001; reject if 'solution' retention among finished Zebra answers is below 95 % or the paired MATH lower bound vs HX1017 is not above 0", cost: "about 3-5 GPU-h of probes plus about 3 GPU-h of scoring, under an hour of wall time on gs15"}
```
