# Recommendation

**Continue with Step 149, including its new fixed-state control KA, and make the next search problem deciding how long to retain the 8-bit state.** Keep the measured-memory verification running alongside it. Defer the general online queue.

The project has finally found a substantial joint allocation effect. At the same accounted memory, keeping the recurrent state's forgetting approximately constant while changing its precision produced **+9.8 points over progressive KV alone on N8**. The next six hours should establish whether that result survives an independently constructed state plan, and whether the current switching rule leaves appreciable accuracy on the table.

The most promising unmeasured allocation is to **keep the 8-bit state through part of the KV 3→2 transition**, converting it only when the expected cost of further KV demotion exceeds the cost of narrowing the state. The current winner, JK, converts as soon as all KV blocks reach three bits. That boundary is convenient. There is no evidence yet that it is optimal.

## What changed in six hours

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

## Why this took three days

The December 24 experiments already showed that the natural accuracy deficit of a state plan could arise mainly from answers failing to finish. On December 25, changing forgetting while retaining identical widths gave A2F roughly ten points over A2u. Moving that intervention to different heads lost 12.8 points. These were strong reasons to distinguish what the state remembers from the noise introduced by storing it (`E-0194/log.md` r813, r1031, r1035).

On December 26, dynamic KV repeatedly beat static allocation, while joint starts lost. At 60.2 MB, Step 106 gained 6.5 points from dynamic KV over the best tested static plan, and adding the high-precision state lost 1.1. Step 115 found a natural timing gain of 11.8 points alongside a state change costing 6.2. The measured KL ranking could favor a state that generated worse answers (`r1192`, `r1312`, Step 114).

The underlying bottleneck was **the unit being priced**. Changing the width changed both the numerical error and the recurrent dynamics. Consequently, an experiment intended to price a state bit could spend most of its statistical power measuring a different forgetting behavior. The latest review, independent idea authors and Step 142 finally carried the earlier causal evidence into the actual codec.

That correction should become permanent. Every candidate width and every conversion in the allocator should come with measured old-content retention and fresh-write response under the chosen law. A candidate that changes those substantially is a different state model and needs a separate comparison.

The project has now made real progress on the user's December 24 goal in `CHARTER.md` §1.1. Its remaining weakness is the user's more specific request at 03:52 on December 27 for a score and search that earn their place (`process/goal_sources.md`).

## Where the search should go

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

### The cheapest decisive comparison

Read Step 148 first. JI uses JK's KV schedule but narrows the state at JS's earlier boundary. That is the appropriate decomposition, already running as r1898–r1905 following the successful r1879 smoke.

If JK beats JI, test one additional arm on N8 using the same law and terminal widths as JK. Call it **late conversion**. After all blocks reach three bits, demote the oldest three-bit blocks to two as required to retain the eight-bit state. Convert once at the last feasible boundary, then use the remaining memory for new blocks without upgrading previously demoted blocks.

This arm shares JK's complete history until JK converts. It directly tests the exchange that no current experiment measures. Freeze the replay score's predicted winner before reading the generated comparison. Reuse JK's two seeds and compare natural accuracy by 12,288, paired by item.

If late conversion beats JK by at least two points with an interval above zero, the three-bit boundary is leaving a consequential opportunity. Search intermediate boundaries and assess transfer to N16. If it loses convincingly, the project has evidence for the point at which further KV demotion is too expensive. If the score predicts the wrong direction, retire this score before expanding it into a head-level queue.

If JI instead explains the JK advantage through KV history, prioritize Step 149 and keep the simpler measured order. A more elaborate search over state conversion times would then have weaker justification.

## Why I would defer a per-text queue

I checked the paired outcome records directly in `E-0194/b/results/pu_d44{a,b}J{K,S}_{math,zebra}.jsonl`, using the same success definition as `code/read144j.py`.

On N8, JK wins 32 individual seed-item comparisons against JS and loses 14. **None of the 200 items has a nonzero JK-versus-JS difference on both seeds.** There are 154 ties on both seeds and 46 items that differ on exactly one.

Even a selector given the correct answer for every individual draw could recover only the 14 JS-only successes above JK, or 3.5 points. A selector required to make one choice per item and given both outcomes in advance has the same ceiling here. The observed differences provide no repeated item-level preference from which to learn that choice.

This is a diagnostic on these two schedules and two seeds. It does not rule out a better intermediate schedule or an informative online signal. It does change the priority. Finding a better common boundary or making the state construction automatic is more credible than building a per-item selector now. Step 141's corrected result of only 0.3% predicted gain from per-text head selection points the same way (`log.md` r1679 correction, 04:54).

The strongest competing direction is the automatic law and terminal-plan recipe in Step 149. I would **run it as written**, with JKA against KA as the primary scientific comparison. The addition of KA after prior k44 was essential. JKA versus K alone changes the forgetting target and terminal widths. JKA versus KA asks whether dynamic state precision earns anything under that same automatically constructed recipe.

Even KA versus K bundles a width-plan change with a law change, so it cannot assign the entire difference to forgetting. That limitation does not invalidate JKA versus KA.

Published progressive KV allocation already supplies a serious baseline, as [PM-KVQ](https://arxiv.org/abs/2505.18610) makes clear. The project's own reviews in `process/prior/k43` and `k44` also identify precedents for preserving decay and prioritizing state precision. The credible contribution is the combination of verified recurrent dynamics, an allocation decision that follows from measured exchange costs, and a win against a fixed-state policy constructed under the same law.

## What still prevents a full result

**Measured memory remains outstanding.** The accuracy engine holds decoded KV in BF16. Partner p76 found that Step 146's packed replay retained an additional decoded history between measurement events, potentially 268 MB. The amended plan correctly requires a cache-off replay with continuous peak and persistent storage reported separately. Run that for JK and K on N4 and N8, verify the two-bit decode discrepancy observed in r1854, and include the conversion. The successful exit of r1865 alone does not establish those claims (`E-0194/plan.md`, Step 146 and p76, `log.md` 08:37–09:04).

The new evidence is also mainly about completing correct answers within budget. On N8, 36 of the 39 additional correct answers for JK over K came from texts only one arm completed. The gain is valuable under the user's natural generation criterion. The project should avoid presenting it as a corresponding improvement in reasoning correctness conditional on completion. The fresh F4 panel and the N16 runs already underway are the right checks. The best feasible static rival and the published-component comparison remain owed.

## How to move faster

The limiting resource in this window was the choice of comparison more than raw generation throughput. The eight completed JR shards used **2.05 GPU-hours** in total (`E-0194/jobs.jsonl`, r1846–r1849 and r1855–r1858). A new N8 arm of similar size is affordable. The four withdrawn JR shards r1850–r1853 consumed zero recorded GPU-hours. Queue changes should not be counted as wasted computation.

Two operational corrections matter for the next window.

- The gs14 inventory listed cards 0–7 although only 0–3 were available to this project. Some runs used 5 and 7 before the correction at 08:14. `process/sites.md` now records the correct range. Make the launcher consume that same authoritative allowlist and reject other card IDs before reserving them. The available evidence does not establish how many GPU-hours were affected.
- Quota pressure interrupted grading at 06:09 and refused runs again at 06:58. The transfer and verification of finished records fixed the immediate problem. Check available space against the next batch's projected output before launch and park completed records proactively. There is no substantiated GPU-hour loss to attribute to these interruptions.

The earlier evidence, blind idea round i1, partner corrections and latest prior review were substantially applied in this window. I found no other consequential missed record that changes the recommendation.

The best use of the next six hours is one automatic-recipe comparison, one genuinely new state-versus-KV exchange if JI warrants it, and the packed-memory verification. Together they can establish whether the current result is a reproducible allocation method, how to choose its switch, and whether it fits the promised memory.

```review
direction: {next: "Finish Step 148 and run Step 149 JKA against KA. If the longer precise state earns the N8 gain, test one later state conversion that spends some 3-to-2 KV demotions before narrowing the state. Predict that comparison using whole-schedule replay under the same matched forgetting law. Complete Step 146 cache-off peak verification alongside it.", why: "Matched forgetting has unlocked a substantial joint gain. The strongest remaining question is whether an automatic state plan retains it and where further state precision ceases to justify sacrificing KV. The current three-bit switching boundary has never faced that exchange.", evidence: "E-0194 r1778 S8L versus FH +15.9 before lowering, r1796 +7.0 over AL with free bytes, r1832 JS versus K +6.0 on N4, r1845 JK versus K +9.8 and JK versus JS +4.5 on N8, r1878 JR versus JK -1.5. N8 d44bJK and d44bJS graded records show zero items with a nonzero order difference on both seeds. E-0198 Step 4 four-bit KV versus progressive KV -0.5 on N16.", test: "JKA minus KA on N8 under the same automatic law and terminal widths. Conditional on JK beating JI, freeze the matched-law replay prediction and compare the latest feasible 8-bit-state conversion against JK on the same 200 N8 items and two seeds, natural accuracy by 12,288, with an item-paired interval.", cost: "Step 149 has 9 GPU-hours budgeted. Approximately 2-3 additional GPU-hours for the late-conversion generation arm from the 2.05 GPU-hours actually used by JR, plus an estimated 1-3 GPU-hours for small calibration replay. Peak verification proceeds separately.", decide: "If JKA beats KA with its interval above zero, carry the automatic recipe to fresh items and the published-component rival. If late conversion beats JK by at least two points with its interval above zero, search intermediate boundaries and test N16 transfer. If the score predicts the wrong direction, drop that score. If JI explains the gain through KV history, retain the simple order and prioritize the automatic recipe. Wide intervals remain unresolved."}
blockers: []
```