## Recommendation

**Find out whether joint allocation still earns accuracy when a fixed 8-bit state can afford the same generation length.** Continue the requested baselines and the main head-wise run. Give the next available experimental capacity to the cheaper KV window test already proposed at 21:43.

This is the most consequential question raised in the last six hours. The project may have discovered a useful general allocation method, or it may have discovered how to recover memory unnecessarily reserved by its own KV implementation. The answer changes both the strongest baseline and the research contribution.

The decisive observation comes from N4. The joint recipe JK scored 373/400 against 328/400 for an 8-bit fixed state with progressive KV. But **by the fixed-state arm's generation deadline, JK had only 325 correct**. All 48 additional correct answers came later (`E-0194/partner/p88.md`, `read168a.txt`, r2365).

Buying those tokens is a legitimate benefit under the user's fixed-memory objective. The question is whether lowering state is necessary to buy them.

### The next six hours

1. **Finish R and the three requested baseline families.** Follow the user's 21:32–21:40 clarification in `process/goal_sources.md`. These are the memory-fitted static GGA+PW split, the published joint quantization port, and PM-KVQ 4→3→2 with fixed 8-bit state. Preserve the same items, prompts, caps and grading. Report the actual state and KV widths, generation limits and peak memory.

2. **Establish the strongest feasible fixed-state control.** Use the new immediate-quantization implementation in `code/joint166u.py` to assess the cost of compressing recent KV. Retain the deployed 8-bit state with PW for this comparison. Hold the KV quantizer, basis and prompt treatment constant between the two window variants. Compare 4-bit recent KV against exact recent KV on the same fixed texts, then check the actual final 2-bit storage requirement and the conversion path.

3. **Generate the decisive comparison on N4 first.** If the cheaper implementation preserves quality and fits, compare R against fixed 8-bit state with the same compressed KV implementation and the same full 5,120-token allowance. Use paired natural answers, count unfinished answers as wrong, and report correctness by the old deadline alongside final correctness. Repeat at N16 if the conclusion could change the method.

4. **Test the score only where it changes a decision.** Compute the disagreement between R and the simple staged allocation identified by p88. On the disagreements, compare the two choices from the same partially compressed history on withheld texts. If there is little disagreement or no measurable advantage, retain the simpler order. The user's 18:02 clarification explicitly permits the search to rediscover a simple policy.

The first two observations can proceed while the baseline jobs run. There is no reason to wait for the whole accuracy table before determining which scientific claim is still available.

## What changed in six hours

The last review's chosen direction was substantially executed. It established that a common damage measure contains useful information. It did not establish that the proposed time-dependent search is responsible for better answers.

| Question | Evidence | What it establishes |
|---|---|---|
| Does the proxy recognize the benefit of delaying state compression? | r2114–r2117, `read157.txt`. JI/JK damage 1.87 [1.70, 2.05], JS/JK 1.83 [1.65, 2.02]. | Yes, including the controlled timing comparison added at 15:52. |
| Does the proxy earn its time dependence? | `exch158.txt`. 75% correct exchanges against 73% without horizon, difference +2 [−4, +2]. r2200 on A2 gave +3 [−3, +7]. | Unresolved. The earlier price beat state-last, but a fixed ranking retained most of its value. |
| Does searching improve generated answers? | r2244, `read159.txt`. GRAD 89.0%, gradual state-last 88.8%, JK 88.0%. | Open. The over-budget reference reached only 89.8% on N8. |
| Does the automatic joint recipe generalize? | r2138, corrected 18:35. Fresh F16 puzzles, 100 items × two seeds, JKA 84.5% against KAr 74.0%, +10.5 [3.0, 18.0]. | A real replication of the joint recipe. Fresh mathematics and the searched method remain untested. |
| Are individual heads worth considering? | `log.md` 19:46 and 21:10. Within-layer variation accounts for 78–81% of state log-price variance and 58–61% of KV log-price variance. r2312 measured about 1% extra attention-kernel time. | Strong justification for head-wise decisions. The withheld KV head damage test was still outstanding at the last recorded update. |
| Is the 9B engine usable? | r2087, 16:44. The amended comparison against Hugging Face's own numerical variation passed on six other prompts. | The engine gate passed. Transfer of the allocation rule has yet to be demonstrated. |

The most informative negative result is in `exch164.txt`. The first head-wise cross-memory price got only **39% [33, 44]** of state-versus-KV 4→3 exchanges right, against 86% for state-last. For the additional 3→2 cut it got **100%** right, against zero for state-last.

There is a substantial signal here. Cheap state heads can be cheaper to lower than a second KV cut. But a two-stage rule already captures much of that signal. The project needs evidence that the numerical price improves decisions within the difficult boundary between the two memories.

## Why the window question now comes first

The project's own ledger makes the alternative unusually promising.

The current cap includes an exact KV reservation of 8,388,608 bytes. The difference between the fixed 8-bit state and the low state is 7,600,384 bytes (`code/mk138b.py:7`, `mk168.py:1–3`). The cap itself is constructed from the low state, the exact reservation and the final compressed blocks (`mk140.py:1–10`).

There is an important qualification to p88's otherwise convincing observation. Its calculation assumes that eliminating the window requires only one additional compressed block. The actual block count is `max(0,(n-128)//128)` (`mk107.py:10`). Depending on the final token position, representing all tokens can require **up to two additional blocks** if the implementation reserves complete blocks. Two 598,016-byte blocks would exceed the available saving by approximately 408 KB before the small cap allowance.

The immediate per-token implementation offers a credible remedy. It charges 4,608 bytes per token at 2 bits and does not retain an exact window (`mk166u.py:1–10`). The fixed-state control therefore deserves an exact per-item feasibility calculation using its actual representation. A successful 4-bit replay alone cannot establish that the full generation limit fits.

There is also a quality confound to avoid. The published joint port changes KV quantization axes, the rotation treatment, state arithmetic, state feedback and prompt handling (`joint166u.py:1–8`). Its accuracy is valuable as a published-method comparison. A direct difference between that port and R cannot isolate the window.

The [original KIVI paper, §4.2.3](https://arxiv.org/pdf/2402.02750) independently motivates checking this assumption. It studies residual length and group size separately and reports substantial sensitivity to group size on GSM8K. The best window for this model and codec remains an empirical question.

**What each outcome changes**

- **Fixed 8-bit state fits and matches R.** The high-value advance is a better KV representation at these caps. Keep the joint solver available and identify where state compression becomes necessary after removing avoidable storage. Establish that regime analytically before buying another large run.
- **It fits but loses to R.** This is much stronger evidence for joint allocation. The accuracy benefit survives equal generation opportunity. Proceed to N16 and isolate which head decisions earn it.
- **It cannot fit, or immediate quantization causes substantial damage.** The exact-window reservation has an observable value. Continue R under the existing constraint and report how much of the gain comes from additional tokens versus improved correctness at the common deadline.

The same deadline decomposition should be applied to P8 immediately when its grades arrive. It costs no generation.

## What the preceding three days explain

The project has repeatedly found that a useful error model and a useful allocation are different achievements.

On December 25, r1095 showed that changing the recurrent forgetting law alone recovered +20.9 points of the deployed +22.1-point difference between HX1017 and DB7 on 746 unused items. This was excellent causal evidence. It identified a large effect and isolated what produced it.

On December 26, r1404 showed that a better deployed-error model improved a measured intermediate quantity, yet r1502 found its generated-answer advantage to be +2.2 [−0.9, 5.4]. Equal weighting of calibration windows produced a clearer +3.3 [0.3, 6.3]. The choice of calibration objective mattered as much as the sophistication of the measurement.

On December 27, the project established a genuine dynamic benefit. Step 142 recovered +7.0 [4.6, 9.4] when the forgetting law was held. Step 144 at N16 obtained 86.2% against 72.0% for KV-only narrowing, +14.2 [9.2, 19.5]. The early advantage repeated before JK's first KV lowering on seed two (`log.md`, 11:43). That earlier result matters because it prevents overgeneralizing the new N4 deadline finding. Starting with a better state really does help against a state that starts low.

The unresolved comparison is against a **strong state that starts high and can remain high**.

This also explains why the project should resist drawing a large conclusion from the new reinforcement score alone. At 21:29 the researcher found that successive rounding errors reinforce in slow-forgetting heads. Step 169 is a well-designed test of that mechanism because it matches two sets on the older squared-error score and bytes while predicting a 1.5–1.7 damage ratio.

Yet `mainR164.txt` already shows R and G have roughly .99 rank correlation. `wid171.txt` and the 21:36 log find only about a 2% forecast improvement in final widths, while A2 receives a markedly worse forecast despite having produced better answers in Step 99.

The problem is no longer a shortage of plausible mechanisms. **The weak link is choosing a mechanism because it explains measured damage before establishing that correcting it changes a consequential allocation.**

## Comparison with the other directions

### Continuing the current course

Continue the main R run and the requested baselines. They directly answer the user's outstanding question and are justified even if Step 169 fails.

The claimed contribution should remain narrower until the comparisons arrive. R's forecast advantage over state-last is 93.6% at N4, 35.7% at N8 and 15.6% at N16. Against a fixed ranking chosen at 4,224 tokens, its advantage at N4 is only 0.2%. Against the 8,192-token ranking at N16, it is 2.4% (`mainR164.txt`).

These are forecast differences under R's own objective. They provide a useful way to select experiments, with no demonstrated conversion into accuracy points.

### Strongest alternative — learn the boundary between state and KV

The best unmeasured alternative is a deliberately simple head-wise policy that uses stable within-memory rankings and learns only where the two rankings should interleave.

This follows directly from the evidence. The layer score, the old fixed ranking and PM-KVQ sensitivity all achieved 94% on the same layer contrasts. The fixed head ranking agreed with the proposed score on 64/64 planned contrasts. Partner p88 found zero disagreements in 128 fresh first-cut forecasts between R and a staged rule. The researcher accepted that finding at 21:41.

The cheapest useful observation is therefore to enumerate **actual conflicting choices under the cap**, especially state versus 4→3 KV, before running further broad sensitivity sweeps. Compare R against the staged rule on withheld histories where the predicted ordering differs. Require a paired advantage in measured damage and evidence that the affected choices occupy a meaningful part of generated sequences.

If it succeeds, the research contribution becomes a defensible cross-memory decision rule. If it fails, a simple policy may be the right answer. Both outcomes are preferable to spending another accuracy campaign distinguishing almost identical schedules.

The window experiment takes priority because it determines whether that cross-memory boundary is reached at all.

## What slowed progress and how to prevent it

Two recurring causes account for the consequential avoidable work.

**The experiment description failed to preserve the user's baseline specification.** At 21:06 the user explicitly mentioned PM-KVQ with state fixed at 8 bits. The recorded interpretation shortened that to progressive KV on a fixed state. `mk168.py` consequently implemented oldest-first lowering. The distinction had already been established at 19:24 in `process/goal_sources.md`. The user corrected it at 21:40.

Eleven completed N16 K8 parts consumed **2.68 GPU-hours** in `E-0194/jobs.jsonl` (r2321, r2329–r2332, r2335–r2340). The incomplete arm will not be read under the 400-text rule. N4 remains useful because it exposed the deadline effect. The replacement P8 implementation was promptly launched.

The durable fix is to have one comparison specification for each requested baseline, containing the paper or implementation, state codec and width, KV quantizer, conversion rule, width sequence, exact-window treatment and budget. Generate the dispatch description and results-table label from that specification. The conflicting K8 entries in `RESEARCH.md` Now and Queue illustrate why an informal arm name is insufficient.

**The score-validation process selected easy contrasts and reused a common noise floor incorrectly.** Steps 157b and 161 initially priced a once-per-text floor once per unit. The correction at 19:39 withdrew the forecast percentages. In Step 159M, the corrected post hoc reading changed exchange accuracy from 58% to 94%, with the independent audit at 20:07 supporting the recalculation. The project now understands this particular floor. The broader issue persists when the score and the simple rival predict identical decisions.

The durable fix is to require a pre-run table showing the reference against itself, separate and combined interventions, the competing policies' disagreement count, and their predicted effect on feasible schedules. That would have exposed both the repeated floor and the non-discriminating fresh-text gate before interpretation.

The team has already improved execution through refill, head-wise packing and use of additional cards. The 20:19 estimate reduced simulated N16 work from 5.2–5.7 to 3.0–3.5 GPU-hours with refill. I found no reliable basis for charging a specific amount of additional idle GPU time. Better experimental selection presently offers a larger credible gain than further dispatch optimization.

## Remaining uncertainty

The latest available experiment log ends at 21:43. I have treated R, the fresh first-cut comparison, Step 169, the within-layer KV damage test and the new published baselines as pending wherever their completed readings were absent. I have not run project code or inspected other reviewers' directories.

The existing progress is substantial, but acceptance under `CHARTER.md` still requires matched measured peak memory. Ledger feasibility and isolated packed-kernel tests do not independently establish that condition for the new arms. The published joint port's lack of error feedback and its other implementation differences should accompany its result.

```review
direction: {next: "Finish R and the three requested baseline families. Establish whether immediate KV compression lets an 8-bit PW state reach the same full generation limit, then compare that control against R at N4 before extending to N16.", why: "The entire observed N4 lead over fixed 8-bit state comes from later answers. The exact KV reservation may be large enough to remove the need for state lowering. Resolving that determines where a joint allocation method is actually valuable.", evidence: "E-0194 r2365, read168a.txt and partner/p88.md: JK 325 versus K8 328 by the common deadline, then 48 additional JK answers. mk138b.py and mk168.py: exact reservation 8388608 B versus state saving 7600384 B. r2244: searched order +0.2 [-2.8,3.2] over gradual state-last. mainR164.txt: R and G rank correlation about .99.", test: "Walk the actual per-token ledger including partial blocks and conversion storage. Compare exact versus immediate KV compression with state, codec and prompt handling held constant on fixed texts. If feasible, generate paired N4 answers with fixed 8-bit state and R using the same KV implementation, report correctness by the old deadline and at 5120 tokens, and measure peak. Separately test R against the staged ranking only on real disagreements.", cost: "CPU ledger and existing-grade analysis first. Budget about 1 GPU-hour for the fixed-text screen and 2 to 4 GPU-hours for the conditional N4 comparison, depending on port throughput. Existing baseline and R jobs continue.", decide: "If fixed 8-bit state reaches full length and matches R, move joint research to a cap where strong fixed-state storage demonstrably fails. If R wins at equal opportunity and peak, extend to N16 and isolate the allocation decisions responsible. If immediate compression cannot preserve quality or fit, retain the window and quantify the value of the extra tokens."}
blockers: []
```