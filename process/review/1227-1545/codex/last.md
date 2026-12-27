# Research review 1227-0945 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-27 09:00.
Reviewers: codex, claude, gemini.
Track kv is worked on by a session of its own beside the lead's: KV cache precision under fixed memory as the output grows; E-0572 / E-0573 of qtopics continue here (E-0195, E-0196, E-0197, E-0198)

Choose on the wake that shows it: `python3 scripts/lab.py choose 1227-0945 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Finish Step 148 and run Step 149 JKA against KA. If the longer precise state earns the N8 gain, test one later state conversion that spends some 3-to-2 KV demotions before narrowing the state. Predict that comparison using whole-schedule replay under the same matched forgetting law. Complete Step 146 cache-off peak verification alongside it.
- why: Matched forgetting has unlocked a substantial joint gain. The strongest remaining question is whether an automatic state plan retains it and where further state precision ceases to justify sacrificing KV. The current three-bit switching boundary has never faced that exchange.
- evidence: E-0194 r1778 S8L versus FH +15.9 before lowering, r1796 +7.0 over AL with free bytes, r1832 JS versus K +6.0 on N4, r1845 JK versus K +9.8 and JK versus JS +4.5 on N8, r1878 JR versus JK -1.5. N8 d44bJK and d44bJS graded records show zero items with a nonzero order difference on both seeds. E-0198 Step 4 four-bit KV versus progressive KV -0.5 on N16.
- test: JKA minus KA on N8 under the same automatic law and terminal widths. Conditional on JK beating JI, freeze the matched-law replay prediction and compare the latest feasible 8-bit-state conversion against JK on the same 200 N8 items and two seeds, natural accuracy by 12,288, with an item-paired interval.; cost: Step 149 has 9 GPU-hours budgeted. Approximately 2-3 additional GPU-hours for the late-conversion generation arm from the 2.05 GPU-hours actually used by JR, plus an estimated 1-3 GPU-hours for small calibration replay. Peak verification proceeds separately.
- decide: If JKA beats KA with its interval above zero, carry the automatic recipe to fresh items and the published-component rival. If late conversion beats JK by at least two points with its interval above zero, search intermediate boundaries and test N16 transfer. If the score predicts the wrong direction, drop that score. If JI explains the gain through KV history, retain the simple order and prioritize the automatic recipe. Wide intervals remain unresolved.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Continue with Step 149, including its new fixed-state control KA, and make the next search problem deciding how long to retain the 8-bit state.** Keep the measured-memory verification running alongside it. Defer the general online queue.

The project has finally found a substantial joint allocation effect. At the same accounted memory, keeping the recurrent state's forgetting approximately constant while changing its precision produced **+9.8 points over progressive KV alone on N8**. The next six hours should establish whether that result survives an independently constructed state plan, and whether the current switching rule leaves appreciable accuracy on the table.

The most promising unmeasured allocation is to **keep the 8-bit state through part of the KV 3→2 transition**, converting it only when the expected cost of further KV demotion exceeds the cost of narrowing the state. The current winner, JK, converts as soon as all KV blocks reach three bits. That boundary is convenient. There is no evidence yet that it is optimal.

#### What changed in six hours

The last review's chosen direction worked unusually well. It turned a succession of negative joint results into a positive method and identified the intervention responsible.

| Test | Result | What it establishes |
|---|---|---|
| Step 142, 410 hard items, two seeds | S8L 47.4 vs AL 40.5, **+7.0 [4.6, 9.4]** | Higher state precision has room when forgetting is held approximately fixed. The extra 7.6 MB was free. |
| Step 144, N4, two seeds | JS 94.2, JK 93.2, K 88.2 | Joint allocation pays at the shorter binding cap. The order remains unresolved. |
| Step 144, N8, two seeds | JK 88.0, JS 83.5, K 78.2 | Joint allocation pays, and keeping the precise state longer wins **+4.5 [1.2, 7.8]** over the other complete schedule. |
| Step 145, N8, two seeds | JR − JK −1.5 [−4.2, 1.2] | Restoring four-bit KV writes after conversion has little demonstrated upside. |
| KV track, N8, two seeds | K 78.2 vs PM-KVQ 72.0 | The independent KV policy is already a strong rival, +6.2 [1.5, 11.2]. |

Sources are `experiments/E-0194/log.md` r1796, r1832, r1845, r1878, `read144j.txt`, `read145.txt`, and `experiments/E-0198/plan.md` Step 5. The joint results are natural accuracy by the respective generation limits, with memory accounted by the ledger.

The strongest causal observation comes from **before any conversion**. At 5,760 cached tokens, S8L and FH had identical state widths and KV settings. Changing the compensation constants yielded 112 versus 47 correct answers, +15.9 [11.7, 20.0]. This is much more informative than comparing an unmatched 8-bit start with a smaller state. The measured retention discrepancy fell from 20.15 to 3.27, although one head remained substantially unmatched and 28 heads had appreciable fresh-write discrepancies (`E-0194/log.md` r1754, r1778, partner p76 at 09:04).

The other selected direction, lowering the final state to 3.5 bits, was correctly eliminated without generation. Its proposed 5,505,024 bytes fall below even the codec's all-two-bit minimum of 5,750,880. Keeping the protected heads would release only about 0.74 MB from HX1017. That arithmetic answered the original proposal cheaply (`E-0194/plan.md`, Step 142).

The KV track also closed a useful branch. Read-weighted demotion gave −0.5 [−4.5, 3.5] on N4. On N16, four-bit KV throughout with free extra memory gave 62.0 against 62.5 for progressive KV. The interval, [−5.0, 4.0], leaves smaller effects unresolved. These findings justify concentrating on the state decision. They do **not** establish that every additional KV demotion is cheap while the state is still at eight bits (`E-0198/plan.md`, Steps 3–4).

#### Why this took three days

The December 24 experiments already showed that the natural accuracy deficit of a state plan could arise mainly from answers failing to finish. On December 25, changing forgetting while retaining identical widths gave A2F roughly ten points over A2u. Moving that intervention to different heads lost 12.8 points. These were strong reasons to distinguish what the state remembers from the noise introduced by storing it (`E-0194/log.md` r813, r1031, r1035).

On December 26, dynamic KV repeatedly beat static allocation, while joint starts lost. At 60.2 MB, Step 106 gained 6.5 points from dynamic KV over the best tested static plan, and adding the high-precision state lost 1.1. Step 115 found a natural timing gain of 11.8 points alongside a state change costing 6.2. The measured KL ranking could favor a state that generated worse answers (`r1192`, `r1312`, Step 114).

The underlying bottleneck was **the unit being priced**. Changing the width changed both the numerical error and the recurrent dynamics. Consequently, an experiment intended to price a state bit could spend most of its statistical power measuring a different forgetting behavior. The latest review, independent idea authors and Step 142 finally carried the earlier causal evidence into the actual codec.

That correction should become permanent. Every candidate width and every conversion in the allocator should come with measured old-content retention and fresh-write response under the chosen law. A candidate that changes those substantially is a different state model and needs a separate comparison.

The project has now made real progress on the user's December 24 goal in `CHARTER.md` §1.1. Its remaining weakness is the user's more specific request at 03:52 on December 27 for a score and search that earn their place (`process/goal_sources.md`).

#### Where the search should go

The existing proof of concept was worth doing. `code/poc143.py` enumerated switch times and approximated the optimum with memory prices. Its predicted 6–24% improvement was subsequently qualified correctly. The reference had unmatched forgetting, and 243 of the 256 fast heads it proposed lowering were already at two bits in HX1017. The strongest fixed-state rival was absent. The original-model KL alternative then failed on all 32 calibration texts (`E-0194/plan.md`, 03:56–05:10, r1769).

There is now a better-defined search space.

- Start at eight-bit state with matched forgetting and four-bit KV.
- Keep oldest-first KV demotion and the same terminal state plan.
- Enumerate the state conversion boundary over feasible 128-token block events, including conversion during the 3→2 KV phase.
- For each boundary, derive the required irreversible KV demotions from the byte ledger. Reject any schedule that exceeds the cap, including conversion storage.

This removes most of the combinatorial difficulty. The central research question becomes whether an automatically derived cost can identify the best boundary.

For a calibration replay, I would score a candidate conversion time \(s\) by

\[
C(s)=\sum_{t} w_t\,
D_{\mathrm{KL}}\!\left(
p_{\text{8-bit, held law, KV4}}(\cdot\mid x_{<t})
\;\Vert\;
p_{\text{schedule }s}(\cdot\mid x_{<t})
\right).
\]

Use complete schedules on independent, unlabeled calibration texts, with the same retention target in both distributions. Use uniform weights over the specified generation horizon for the first test, removing any need to predict completion or fit benchmark outcomes. The reference can exceed the deployment cap during calibration. The candidate cannot.

The important change from Step 143 is that the reference represents the **chosen recurrent dynamics**, and the replay measures the actual combined state and KV history. It avoids adding independently measured damages whose interaction is unknown. This score remains a hypothesis. Its first obligation is to predict a consequential choice correctly.

#### The cheapest decisive comparison

Read Step 148 first. JI uses JK's KV schedule but narrows the state at JS's earlier boundary. That is the appropriate decomposition, already running as r1898–r1905 following the successful r1879 smoke.

If JK beats JI, test one additional arm on N8 using the same law and terminal widths as JK. Call it **late conversion**. After all blocks reach three bits, demote the oldest three-bit blocks to two as required to retain the eight-bit state. Convert once at the last feasible boundary, then use the remaining memory for new blocks without upgrading previously demoted blocks.

This arm shares JK's complete history until JK converts. It directly tests the exchange that no current experiment measures. Freeze the replay score's predicted winner before reading the generated comparison. Reuse JK's two seeds and compare natural accuracy by 12,288, paired by item.

If late conversion beats JK by at least two points with an interval above zero, the three-bit boundary is leaving a consequential opportunity. Search intermediate boundaries and assess transfer to N16. If it loses convincingly, the project has evidence for the point at which further KV demotion is too expensive. If the score predicts the wrong direction, retire this score before expanding it into a head-level queue.

If JI instead explains the JK advantage through KV history, prioritize Step 149 and keep the simpler measured order. A more elaborate search over state conversion times would then have weaker justification.

#### Why I would defer a per-text queue

I checked the paired outcome records directly in `E-0194/b/results/pu_d44{a,b}J{K,S}_{math,zebra}.jsonl`, using the same success definition as `code/read144j.py`.

On N8, JK wins 32 individual seed-item comparisons against JS and loses 14. **None of the 200 items has a nonzero JK-versus-JS difference on both seeds.** There are 154 ties on both seeds and 46 items that differ on exactly one.

Even a selector given the correct answer for every individual draw could recover only the 14 JS-only successes above JK, or 3.5 points. A selector required to make one choice per item and given both outcomes in advance has the same ceiling here. The observed differences provide no repeated item-level preference from which to learn that choice.

This is a diagnostic on these two schedules and two seeds. It does not rule out a better intermediate schedule or an informative online signal. It does change the priority. Finding a better common boundary or making the state construction automatic is more credible than building a per-item selector now. Step 141's corrected result of only 0.3% predicted gain from per-text head selection points the same way (`log.md` r1679 correction, 04:54).

The strongest competing direction is the automatic law and terminal-plan recipe in Step 149. I would **run it as written**, with JKA against KA as the primary scientific comparison. The addition of KA after prior k44 was essential. JKA versus K alone changes the forgetting target and terminal widths. JKA versus KA asks whether dynamic state precision earns anything under that same automatically constructed recipe.

Even KA versus K bundles a width-plan change with a law change, so it cannot assign the entire difference to forgetting. That limitation does not invalidate JKA versus KA.

Published progressive KV allocation already supplies a serious baseline, as [PM-KVQ](https://arxiv.org/abs/2505.18610) makes clear. The project's own reviews in `process/prior/k43` and `k44` also identify precedents for preserving decay and prioritizing state precision. The credible contribution is the combination of verified recurrent dynamics, an allocation decision that follows from measured exchange costs, and a win against a fixed-state policy constructed under the same law.

#### What still prevents a full result

**Measured memory remains outstanding.** The accuracy engine holds decoded KV in BF16. Partner p76 found that Step 146's packed replay retained an additional decoded history between measurement events, potentially 268 MB. The amended plan correctly requires a cache-off replay with continuous peak and persistent storage reported separately. Run that for JK and K on N4 and N8, verify the two-bit decode discrepancy observed in r1854, and include the conversion. The successful exit of r1865 alone does not establish those claims (`E-0194/plan.md`, Step 146 and p76, `log.md` 08:37–09:04).

The new evidence is also mainly about completing correct answers within budget. On N8, 36 of the 39 additional correct answers for JK over K came from texts only one arm completed. The gain is valuable under the user's natural generation criterion. The project should avoid presenting it as a corresponding improvement in reasoning correctness conditional on completion. The fresh F4 panel and the N16 runs already underway are the right checks. The best feasible static rival and the published-component comparison remain owed.

#### How to move faster

The limiting resource in this window was the choice of comparison more than raw generation throughput. The eight completed JR shards used **2.05 GPU-hours** in total (`E-0194/jobs.jsonl`, r1846–r1849 and r1855–r1858). A new N8 arm of similar size is affordable. The four withdrawn JR shards r1850–r1853 consumed zero recorded GPU-hours. Queue changes should not be counted as wasted computation.

Two operational corrections matter for the next window.

- The gs14 inventory listed cards 0–7 although only 0–3 were available to this project. Some runs used 5 and 7 before the correction at 08:14. `process/sites.md` now records the correct range. Make the launcher consume that same authoritative allowlist and reject other card IDs before reserving them. The available evidence does not establish how many GPU-hours were affected.
- Quota pressure interrupted grading at 06:09 and refused runs again at 06:58. The transfer and verification of finished records fixed the immediate problem. Check available space against the next batch's projected output before launch and park completed records proactively. There is no substantiated GPU-hour loss to attribute to these interruptions.

The earlier evidence, blind idea round i1, partner corrections and latest prior review were substantially applied in this window. I found no other consequential missed record that changes the recommendation.

The best use of the next six hours is one automatic-recipe comparison, one genuinely new state-versus-KV exchange if JI warrants it, and the packed-memory verification. Together they can establish whether the current result is a reproducible allocation method, how to choose its switch, and whether it fits the promised memory.

## D2 (direction)
- next: Keep steps 146-149 running. Before N16, step 147 and JI are graded, freeze a one-factor time model (8-bit held-law phase advances about 1/s faster, s fitted on N8) and its predictions for those three; read where the extra ~770 tokens sit in the 308 both-ended N8 texts; run ceiling arm JC on N8 (8-bit held-law state never lowered, K's KV schedule, over the cap).
- why: Every joint gain is earlier ending with both-ended texts equally right, so tokens are a common unit for state and KV; JK's order is published advice, and the user asked for a score and search. JC bounds what any queue can add to JK; JI covers only 1,900 tokens.
- evidence: read142t.txt (157/157 right, 4,387 vs 5,316 tokens); read144_b.txt (JK-K +9.8, both ended 297/294, 6,748 vs 7,521; JK 143 by 6,341 vs K 147 by 7,365); plan.md 1277, 1303, 1309, 1313; r1796, r1832, r1845, r1878; E-0198 log 05:55, 08:35; prior k44; arXiv 2611.12127
- test: JC - JK on N8, two seeds, L40S, natural, right by 12,288, paired; beside it the frozen model's predicted JK-K on N16, JS-K on F4 and JK-JI against the graded values; cost: model and text reading: no GPU, about 1 h; JC: about 4-5 GPU-h (8 parts x 0.5-0.6 h)
- decide: if the model's predictions fall inside the graded intervals and JC - JK >= +3 with the interval above 0 then build a graded state conversion priced in tokens saved per byte and test it against JK on N8; if the model holds and the upper end of JC - JK is under +3 then JK is near the ceiling: build no queue, state the method as held law plus state last with the token unit as its reason, and spend on peak, fresh items, second model and steps 149/150; otherwise (model misses) keep JK as an empirical arm and look at what differs beyond ending before any score is claimed

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1227-0945

#### Recommendation

**Keep the validation queue running (steps 146–149), and add two things that turn JK from one hand-made schedule into a method: a frozen "time" model of the win, and one over-cap ceiling arm.**

The records now say one thing on four panels: a more precise state with the forgetting held does not make answers more correct, it makes them arrive sooner.

| Panel | Both-ended texts, right | Tokens there (joint / rival) | Ratio |
|---|---|---|---|
| 410 hard, S8L vs AL, seed 1 (`read142t.txt`) | 157 / 157 | 4,387 / 5,316 (median) | 0.83 |
| N4, JS vs K (`plan.md` 1277) | 339 / 339 | 2,302 / 2,704 | 0.85 |
| N8, JK vs K (`read144_b.txt`) | 297 / 294 of 308 | 6,748 / 7,521 | 0.90 |

Under a fixed memory, tokens are bytes, so this is a common unit for state and KV. At the lead's figure of 1 MB = 214 tokens of 2-bit KV, 770 tokens saved is about 3.6 MB. KV precision appears to act the same way: track kv's 4-bit-throughout against lowered KV is level among both-ended texts (130 / 129, `E-0198/log.md` 05:55).

Three steps, in this order:

1. **Freeze a one-factor time model before N16, step 147 and JI are graded (no GPU).** The model: while the state is 8 bit with the law held, the text advances about 1/s times faster (s roughly 0.86–0.91), and at rate 1 after the conversion. My own check on `read144_b.txt`: JK has 143 right by 6,341 tokens and K has 147 by 7,365 (ratio 0.86); JK has 83 by 5,445 and K reaches 83 near 5,950 by interpolation (0.91). Fit s on N8 and write the predicted JK − K on N16, JS − K on F4 and JK − JI. The r1866–r1877, r1880–r1897 and r1898–r1905 outputs are not graded yet, so this prediction can only be made now.
2. **Read where the extra ~770 tokens sit (no GPU).** In the 308 N8 texts both arms ended, find where the final answer first appears in the thinking in each arm. If it appears at the same place and K closes later, the cause is hesitation to close. If it appears later in K, the noisy state solves more slowly. The first makes the closing-chance probe (`plan.md` 158, the one proxy that has predicted free generation, via A2F) the price; the second does not.
3. **Run one ceiling arm, JC, on N8 (two seeds, L40S).** State 8 bit with the held law and never lowered, KV schedule as K, over the cap. JC − JK bounds what any smarter state schedule or queue can add to JK.

#### Why this and not only the current course

- **Continuing as planned is right but incomplete.** Steps 146 (peak), 147 (fresh items), N16, 148 (JI) and 149 (JKA / KA) test whether the win is real and survives without the hand-made plan. None of them says what the score and search are, which is what the user asked for at 03:45 and 03:52 (`goal_sources.md` 262–264).
- **JK's order is published advice.** State last is what 2611.38968 recommends (`plan.md` 1303), and prior k44's Claude verdict was STOP on every allocation part. What remains ours is the held law plus the change of state inside a text; a unit that prices both memories would be the method.
- **Ceiling-first is what made this window fast.** S8L (free bytes, 06:09) opened the state side after ten in-cap arms had lost; C − H closed the KV rule line at 08:35. JC is the same move for the queue question.
- **JI alone cannot answer it.** JI separates only the roughly 1,900 tokens between JS's and JK's conversions (`plan.md` 1309). JC measures all the room that is left.
- **The published neighbour does not cover it.** [Lost in Rounding (2611.12127)](https://arxiv.org/abs/2611.12127) shows bf16 state rounding lengthens reasoning, but it stays at 16 bits and prices nothing in tokens or under a cap (abstract opened).

The user said on 12-26 (01:41, 02:44) that output length must not be the axis and that a score needs a mathematical model. The time model is a model, not an ending rule, but it does put length at the centre. Put the three-row table above to the user with that said plainly, rather than adopting it silently.

#### Strongest unmeasured alternative

**A free change of the forgetting law on K that buys the same speed-up without any state bits.** 2611.40077 reports 12–19 % shorter thinking from doubled decay (k44), about the size of the 8-bit phase's saving. Against it: the published decay rules cost the puzzles 12.5 points in the 7 MB plan (`log.md` 480, 523), and step 149's KA − K already measures a law change at fixed widths. I would not buy a separate arm; read KA − K as this test. If KA comes within about 3 points of JK, the memory trade is in doubt.

#### Progress

**Six hours.** The last choice (D1 + D2) was decided fast and correctly.

- **Room above 4.4 bit exists once the law is held.** S8L − AL is +7.0 [4.6, 9.4] on two seeds (r1796); the same 8 bits without the held law lose (FH 34.1).
- **The downward side was closed by arithmetic.** Below 4.4 bit the state frees at most 0.74 MB (04:13), so no run was needed.
- **First joint win at equal ledger memory.** N4: JS − K +6.0 [2.2, 9.8] (r1832). N8: JK − K +9.8 [5.2, 14.8], JK − JS +4.5 [1.2, 7.8] (r1845). Against PM-KVQ, JK is +16.0 [11.5, 20.8] (`log.md` 09:10).
- **The KV side has little left.** Read-weighted order −0.5 [−4.5, 3.5]; 4 bit throughout against lowered KV on N16 62.0 / 62.5; JR dropped at −1.5 [−4.2, 1.2] (r1878).
- **Two proxies failed cheaply.** Step 141's P1 and P2 fail; step 143 fails (KL to the original is larger for the plan that answers more, 32 of 32 texts).

**Three days.** 12-24 found the ranking is who ends; 12-25 that the law reproduces HX1017; 12-26 gave nine nulls for a state/KV exchange; 12-27 separated bits from forgetting and got the win.

**Goal: still NOT MET.** The comparison is by ledger, not measured peak, and p76 showed step 146 as built measures tensor sizes only (fix taken at 09:04). Fresh items, N16, a second model and the automatic law are owed. 36 of JK's 39 extra N8 answers are texts only one side ended.

**Root cause where it stalled before.** Arms mixed precision with a moving forgetting law, and no free-bytes ceiling was run first. Both are now fixed; the remaining weak link is that the win has no stated cause or unit.

#### Work bought twice or lost

- **Arms on different card kinds could not be compared.** H ran on other cards than S and P, so H − P was not quotable and track kv's C − H carried +4.0 before any lowering. K was run again on L40S for N4, N8 and N16 (about 30 parts; my estimate 10–15 GPU-h). It happened because track kv's Slurm jobs took any card. The change: the job script of every arm in a frozen comparison pins the card kind (done by hand since 06:18; make it a check).
- **Two gs14 cards belonging to another user were used** (r1794–r1843 in part), because `sites.md` listed 0–7; corrected at 08:14.
- **Quota stopped an end-rule run at 05:54** and refused one of track kv's; parking fixed it, about half an hour of wall time each.

Nothing else of consequence was missed.

#### Uncertainties

- The speed factor is read from both-ended texts, which are a selected set; s may differ on texts that do not end.
- How the gain depends on cap slack is unknown; on 33 shared prompts the lead was gone by 8,192 (p74).
- I did not open the per-item grade files, step 146's outputs or E-0195 to E-0197. I ran no code and opened no other review folder.

## D3 (direction)
- next: Finish reading F4 (Step 147), N16 (Step 144), and JI (Step 148); immediately run Step 149 (JKA vs KA on N8, two seeds) and fix Step 146 to measure continuous device peak without Z.sh while auditing the +107.7 MB fixed['rest'] and +55.1 MB conversion working-memory gap in HjS/HjK vs K. Do not build an online per-head joint queue yet; if JKA - KA and continuous peak pass, go straight to Step 150 (published static+decay stack rival) and second-model transfer (Qwen3.5-9B or Nemotron-3-Nano-4B).
- why: Step 144 achieved the first equal-ledger joint wins (+6.0 N4, +9.8 N8 vs K, +16.0 vs PM-KVQ) and track kv closed the KV-only line, so the only remaining blockers to D1 are (1) removing hand-picked HX1017 via an accuracy-free law/plan tested at equal law (JKA - KA), (2) proving continuous physical peak parity (not just packed tensor sizes), and (3) excluding a static forgetting-rate rival and testing transfer.
- evidence: E-0194 r1796 (+7.0 [4.6, 9.4] S8L ceiling); r1832 read144_a.txt (N4 JS - K +6.0 [2.2, 9.8]); r1845 read144_b.txt & pm149.txt (N8 JK - K +9.8 [5.2, 14.8], JK - P +16.0 [11.5, 20.8], JK - JS +4.5 [1.2, 7.8]); E-0198 r101/r138/r150 (C - H +0.5 [-2.8, 3.8] paired, K - P +6.2 [1.5, 11.2]); E-0194 prior/k44/answer.md; E-0194 runs/r1865/log.txt (HjS/HjK fixed['rest'] 186.3 MB vs K 78.5 MB, conversion work 93.8 MB vs 38.7 MB) & partner/p76.md (Z.sh 268 MB).
- test: Step 149 on N8 (200 items x 2 seeds, L40S, limit 12,288, equal cap): JKA minus KA (same accuracy-free A2F law and A2 terminal widths, only the dynamic 8-bit->4.4-bit state phase and KV-first order differ), paired with Step 146 continuous-peak replay of JK and K without Z.sh and with fixed['rest'] + conversion work reconciled; plus one 3 GPU-h static-state + uniform-decay (2611.40077) + K control on N8 if JKA - KA passes.; cost: 9 GPU-h for Step 149 (JKA + KA on N8, two seeds) + ~1 GPU-h for fixed Step 146 continuous-peak audit + ~3 GPU-h for the static-state uniform-decay rival (Step 150).
- decide: If JKA - KA has 95% CI > 0 on N8, continuous peak of JK matches K within the cap after removing harness-only buffers, and JKA beats the static-state uniform-decay stack, proceed directly to second-model transfer (Qwen3.5-9B / Nemotron-3-Nano-4B) and fresh N8 items; if JKA - KA <= 0 or static + uniform-decay matches JK, retire the mid-generation state-precision switch and report that the gain is the static forgetting law; if peak memory exceeds the cap due to real two-plan runtime overhead, charge that overhead to JK's cap and re-test.

### D3: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Let the three in-flight validation runs finish (`Step 147 F4`, `Step 144 N16`, `Step 148 JI`), then make `Step 149` (`JKA` vs `KA` on N8) and a fixed `Step 146` continuous-peak audit the immediate gating priority—and do not build an online per-head/per-block joint queue (`Step 141` / `c127` step 4) yet.**

In the last six hours, the project broke a three-day impasse: decoupling the state’s forgetting law from its bit width (`Step 142 S8L`, `+7.0 [4.6, 9.4]`) produced the **first equal-ledger dynamic joint wins** over both KV-only `4→3→2` (`K`) and `PM-KVQ` (`Step 144`: `+6.0 [2.2, 9.8]` on N4; `+9.8 [5.2, 14.8]` vs `K` and `+16.0 [11.5, 20.8]` vs `PM-KVQ` on N8). Meanwhile, track kv closed the KV-only lowering line (`C - H = +0.5 [-2.8, 3.8]` on paired N8/N16).

The project is now closer to the user’s goal than at any point in three days, **but two unproven pillars sit directly between the current result (`JK`) and a defensible D1 claim**:
1. **Hand-made `HX1017` dependence:** `JK`’s target forgetting law and terminal 4.4-bit widths both come from `HX1017`, which was selected by accuracy on the 634 dev items. As [k44/answer.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/prior/k44/answer.md) notes, the individual ingredients (integer widths, decay-preserving scales, KV-first lowering, faster decay for stopping) are published in kind; the novel claim rests on whether **an accuracy-free recipe (`JKA`) beats its matched-law KV-only control (`KA`)** by switching state precision mid-generation at equal memory.
2. **Unverified physical peak memory:** The `Step 146` smoke ([log.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/runs/r1865/log.txt)) verified exact packed *tensor* sizes (`23.05 MB` = ledger), **but** in addition to the `268 MB` decoded-KV cache `Z.sh` caught by [p76.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p76.md), `r1865` shows `HjS`/`HjK` holding **`186.3 MB` in `fixed['rest']` vs `78.5 MB` for `K`/`S`/`PMK` (+107.7 MB persistent)** and **`93.8 MB` transient conversion working memory vs `38.7 MB` for `K` (+55.1 MB)**. On a 40–78 MB cap, that extra ~108 MB must be audited (harness scaffolding vs real two-plan runtime overhead) and eliminated before claiming equal peak memory.

#### Why this beats continuing as planned and the strongest alternative
- **Compared with continuing as planned:** The current queue (`F4`, `N16`, `JI`, `Step 149`, `Step 146`) is already well aimed. The two changes to make now are: **(a)** audit and strip the `+107.7 MB` `rest` and `+55.1 MB` conversion working-memory gap inside `Step 146`’s `Z.sh`-free replay before declaring `HOLDS`; **(b)** even if `JI` shows `JK - JI > 0`, **skip building a per-head online joint queue** until `JKA - KA`, continuous peak, and a second model pass. A single whole-state switch (`JK`) already earns `+9.8` on N8 (above KV 4-bit throughout over cap at `83.2`), while `Step 141` (`P3`) showed per-text head choice adds `0.3%` in KL and `Step 145` (`JR`) showed post-conversion KV reinvestment adds `-1.5 [-4.2, 1.2]` ([read145.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read145.txt)).
- **Strongest unmeasured alternative:** **Static 4.4-bit state with explicit forgetting acceleration (`2611.40077`) + `K`’s KV `4→3→2`**, with no 8-bit state phase at all. On N8, `36` of `JK`’s `39` extra answers over `K` come from single-side finishers (`both ended`: `297` vs `294` of `308`, mean tokens `6,748` vs `7,521`; [read144_b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read144_b.txt), [p76.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p76.md)), and on `Step 142`’s shared prompts (`S8L` vs `AL`), a `+15` lead at 5,120 shrank to `+1` (`66` vs `65`) by 8,192 ([p74.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p74.md)).
  - **Cheapest observation that could overturn this recommendation (~3 GPU-h on N8, two seeds):** Run `K` (static 4.4-bit state + KV `4→3→2`) with **uniform decay acceleration (`2611.40077`)** sized on calibration text (no answers) to match `JK`’s median thinking length—or read it directly as `Step 150`’s published-stack rival (`DB7`/GGA+PW with held decay + uniform `κ` + `K`). If static 4.4-bit + simple decay acceleration reaches `JK`’s `88.0`, then the mid-generation 8-bit→4.4-bit state switch is unnecessary and the entire gain is a static length/forgetting control.

---

#### Progress

#### Last six hours (12-27 03:45 → 09:45)
A decisive turnaround across ~170 lead runs (`E-0194 r1739–r1905`) and ~120 KV runs (`E-0198 r33–r151`):
- **Last chosen direction (`1227-0345 D1 + D2`) — settled and transformed the project:**
  - **D2 (`S35L`, below 4.4 bits):** Closed cleanly by arithmetic without GPU cost ([plan.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/plan.md#L1218-L1220)): all heads at 2-bit is already `5.75 MB`, and keeping the 58 protected heads leaves at most `0.74 MB` below `HX1017` (~360 tokens of 4→3 KV).
  - **D1 (`S8L` ceiling, Step 142):** **Confirmed `ROOM ABOVE`** on 410 hard items (`r1778`, `r1796`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L2936-L2952)): holding `HX1017`’s forgetting law at 8-bit+PW via constants (`U8h`, smoke `r1754` PASS) scored **`47.4` vs `40.5` (`+7.0 [4.6, 9.4]`, two seeds)** over `AL` (`puzzles +11.4 [7.9, 15.0]`, `maths +2.2 [-0.5, 5.0]`), and **`+15.9 [11.7, 20.0]`** over unmatched 8-bit `FH` at 5,760 cached tokens where KV is identical.
  - **D1 track kv (`E-0198` Steps 2–5):** Read-weighted KV lowering (`R`, `r55`) scored `86.2` vs oldest-first `H` `86.8` (`-0.5 [-4.5, 3.5]`). `K` (`4→3→2` oldest-first on L40S) beat published `PM-KVQ` by **`+5.5 [1.0, 9.8]`** on N4 (`r111`) and **`+6.2 [1.5, 11.2]`** on N8 (`r150`). Against KV 4-bit throughout (`C`, over cap), `H` trailed by only `+1.5 [-3.0, 6.0]` on paired N8 seed 2 (`r101`) and `-0.5 [-5.0, 4.0]` on paired N16 seed 1 (`r138`; pooled `+0.5 [-2.8, 3.8]`), closing the KV-only rule line ([E-0198/log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0198/log.md#L216-L234)).
  - **What `D1+D2` left open:** Accuracy-free law/plan (`Step 149`), continuous physical peak (`Step 146`), fresh items (`Step 147`), N16 (`Step 144 N16`), and a second model.
- **First equal-ledger dynamic joint wins (`Step 144`):**
  - **N4 (two seeds, L40S, `r1832`, [read144_a.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read144_a.txt)):** `JS 94.2` (`+6.0 [2.2, 9.8]` vs `K 88.2`, `+11.5` vs `PM-KVQ`, `+24.8` vs static 2-bit), `JK 93.2` (`+5.0 [1.0, 9.0]` vs `K`); `JK - JS = -1.0 [-3.8, 1.8]` OPEN. Gain is on puzzles (`+7.1`); maths `-2.0 [-9.1, 4.8]` (only ~25 items).
  - **N8 (two seeds, L40S, `r1845`, [read144_b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read144_b.txt), [pm149.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/pm149.txt)):** `JK 88.0` (**`+9.8 [5.2, 14.8]`** at 97.5% vs `K 78.2`; **`+16.0 [11.5, 20.8]`** vs `PM-KVQ 72.0`; `maths +10.4 [3.3, 17.8]`, `puzzles +9.2 [4.9, 13.9]`), `JS 83.5` (`+5.2 [0.8, 9.8]` vs `K`), **`JK - JS = +4.5 [1.2, 7.8]`**.
- **Clean negative controls:** `Step 141` (`r1679`, corrected 04:54) refuted analytic growth (`P1/P2` FAIL) and per-text choice (`P3` `0.3%`); `Step 143` (`r1769`) refuted KL-to-FP16-original (`32/32` farther); `Step 145` (`JR`, `r1878`) dropped post-conversion 4-bit KV reinvestment (`-1.5 [-4.2, 1.2]`).
- **In flight at 09:45:** `Step 147 F4` (`r1866–r1877`), `Step 144 N16` (`r1880–r1897`; rival `K` graded at `59.0`, `E-0198 r151`), `Step 148 JI` (`r1898–r1905`, smoke `r1879` PASS), and `Step 149` (`JKA`/`KA`) under construction.

#### Three-day arc and root cause
- **12-24/25:** Showed `HX1017`’s lead over `DB7`/exact state is ~91% head-specific forgetting speeding completion.
- **12-26 → 12-27 03:45:** Nine nulls/losses on dynamic joint arms because higher state bit width silently slowed forgetting.
- **12-27 03:45 → 09:45:** Holding the forgetting law across widths reversed the sign (`-7.8 → +7.0` ceiling; `+6.0` N4, `+9.8` N8 in-cap).
- **Goal status:** **NOT YET MET**, because the current win still uses hand-picked `HX1017`, ledger bytes rather than continuous device peak, dev-overlapping panels, and one 4B model.

---

#### Records Missed, Duplicate Work, and GPU Time Lost

- **Cross-card-kind duplicate `H → K` runs (~13–14 GPU-h lost):** Track kv had already established on 12-26 (`E-0198 step 1d`, [tracks_told.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/process/tracks_told.jsonl) 21:2x) that different GPU architectures diverge at token 17 and shift accuracy by ~5 points. Yet track kv ran N4 `H` (`r33–r40`), N8 `H`/`C` seed 1 (`r56–r63`), and N16 `H` (`r103–r110`) on RTX 6000 Ada / PRO 6000 while the lead ran L40S, forcing full L40S repeats (`K`) on N4 (`r75–r90`, ~2.4 GPU-h), N8 (`r71–r74`, `r91–r94`, `r114–r121`, ~5.6 GPU-h), and N16 (`r140–r147`, ~5.6 GPU-h), plus an unpaired N8 `C - H` seed 1 (`+4.0` before lowering).
  - *Why it could happen:* Neither [sites.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/sites.md) nor the cross-track launch scripts pinned one GPU architecture (`PART=L40S`) for paired arms.
  - *One change that ends it:* Pin a single comparison GPU architecture (`PART=L40S` in Slurm, matching `gs14`) in the shared launch config used by both tracks for any arm entering a cross-track comparison.
- **Shared-resource config slips (corrected during the window):** `sites.md` still listed `gs14` GPUs `0-7` although `4-7` belong to another user (`balatro`), causing unauthorized jobs on cards 5/7 (`r1794–r1843` in part, 06:18–08:14; fixed at 08:14, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L3030)). `/data-store1` hit its 50 GB quota floor twice (05:43–06:58), stalling launches ~30–40 min until 60 GB of closed runs were parked; login-node OOM killed `r1805`/`r1806` while waiting.
- **No scientific record of consequence was missed** in this window; partner reviews (`p71–p76`), prior checks (`k41–k44`), and consult `c127` were read and applied promptly.

---

#### Material Uncertainties

- **Automatic recipe strength (`Step 149`):** `A2F` (Step 80) is weaker than `HX1017` on 5–6 house puzzles ([plan.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/plan.md#L1317)); `JKA - KA` tests whether the dynamic state switch still pays under an accuracy-free law, even if `JKA` trails `JK`.
- **Fresh-item task mix (`Step 147 F4`):** `F4` is 50/50 maths/puzzles vs 12.5/87.5 in `N4`; reweighting `N4` to 50/50 gives `JS +2.6`, `JK +0.3` ([p76.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p76.md)).
- **Source of `Step 146`’s extra memory:** Whether the `+107.7 MB` in `fixed['rest']` and `+55.1 MB` conversion working memory in [r1865/log.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/runs/r1865/log.txt) are test-harness artifacts or real two-plan state overhead is unknown until profiled without `Z.sh`.
- **Scope read:** I read `PROMPT.md`, `root.txt`, `event.md`, `last.md`, `RESEARCH.md` (Now), `prompts/gap.md`, `process/goal_sources.md`, `process/tracks_told.jsonl`, `E-0194/plan.md` (lines 1160–1329), `E-0194/log.md` (lines 2850–3088), `E-0198/log.md` (lines 100–234), `E-0194/partner/p74–p76.md`, `read144_{a,b}.txt`, `read145.txt`, `pm149.txt`, `process/consults/c127/{answer,claude}.md`, `E-0194/prior/k43–k44/answer.md`, `E-0194/runs/r1865/log.txt`, and `E-0194/code/peak146.py`. I ran no project code, wrote nothing, and opened no other review folders.


## The researcher's choice
{"review": "process/review/1227-0945", "time": "2026-12-27 09:54", "chosen": "D1 D2 D3", "why": "Compatible: all three keep 146 to 149. From D3 the order (automatic recipe, true peak, published rival, second model before any queue); from D2 the frozen time model (done: it misses by half on its own panel, so tokens saved are no price) and the ceiling arm JC; from D1 the late conversion, only if JC shows room.", "test": "JKA - KA on N8, two seeds (interval above 0), and JC - JK on N8 (at least +3 with the interval above 0, else no queue)"}
