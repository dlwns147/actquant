# Research review · 12-27 03:45

## Recommendation

**Build the first joint allocator around a measured choice between two ways of freeing the same memory, with the state’s forgetting behavior held fixed.** Combine steps 141 and 142 into one experiment. Give that priority over another full generation run that changes only the starting state.

The finding worth pursuing is that state precision changes two things at once. It changes numerical error and how long information survives. KV precision has a different consequence. The project now has evidence that increasing state precision can actually reduce accuracy, even before the memory limit is reached. A joint allocator that treats both kinds of precision as interchangeable protection against noise can therefore make the wrong decision from its first token.

The proposed contribution is a way to separate those effects and then choose between the two memories.

1. **Preserve a useful state behavior across widths.** Use the compensation constants to reproduce HX1017’s retention and new-write gain at 8 bits + PW and at lower widths. Verify both in the running codec. HX1017 is the experimental reference. A2F supplies the subsequent benchmark-free alternative.
2. **Measure the cost of delaying a downgrade.** From the same carried state and KV cache, compare lowering a group of state heads now with lowering an equal number of bytes of KV now. Make the opposite downgrade later, so that both paths finish with identical widths. Measure the difference in accumulated prediction loss on independent calibration texts.
3. **Use that difference to choose the order.** At each memory pressure point, defer the downgrade whose postponement saves more prediction loss per byte. Protect the state heads whose damage grows strongly after conversion. Use a fixed ordering if the calibration evidence shows no reliable benefit from adapting it.

The second step is the important addition to the current proposal. The decision is which downgrade can wait until the **next** memory pressure point. Pricing each downgrade independently over the entire remaining output assumes that its alternative never happens. In a binding budget, both often happen.

This is a concrete prediction the project can test within six hours. A state group that looks expensive over a long horizon may be cheap to lower for the short interval until the alternative would also have to be lowered. Conversely, a group whose early degradation persists after the two schedules meet deserves protection. The measured difference between the two orders settles which case applies.

## What changed in six hours

The previous review’s two selected directions have substantially answered their questions.

| Test | Result | Consequence |
|---|---|---|
| Step 133, r1480, 22:39 | On 746 other items, E32 beat DB7 by 5.0 points [2.3, 7.6] and trailed HX1017 by 10.6. | The improvement over the published cost transferred. The large gap to the strongest existing plan remains. |
| Step 134, r1502, 22:56 | Changing the error model alone earned +2.2 [−0.9, 5.4]. Equal weighting of calibration windows earned +3.3 [0.3, 6.3] with the new error. | There is insufficient evidence to credit the closed-loop error itself. The interaction was large, but the equal-weight plain-error plan was exceptionally weak. |
| Step 135, r1501, 01:32 | On 183 items originally answered in 8K–16K tokens, two seeds at 16K, exact state scored 73.0 against HX1017’s 82.5. It finished 1,192 tokens later. | The longer deadline did not restore the expected benefit of greater state precision. The effect was concentrated in mathematics. |
| E-0198, 01:33 | On the same long class, lowering KV from 3 to 2.31 mean bits cost an estimated 0.5 points [−1.4, 2.5]. Only 26% reached the lowering. | This budget offered little demonstrated room for recovering KV accuracy. The cost among exposed items remains uncertain. |
| Step 138, r1615/r1618, 02:25–02:30 | At 98.5 MB, static 2-bit KV scored 89.3, progressive KV 92.7, PM-KVQ 92.0 and joint exact-state-first 90.7. Progressive KV minus PM-KVQ was +0.8 [−0.9, 2.5]. | Dynamic KV helps against uniform static KV. No advantage over the published dynamic rival was demonstrated. |
| Step 139(c), r1659/r1671, 03:37–03:39 | Starting at 8 bits + PW lost 7.8 [−11.7, −3.9] against HX1017 from the beginning on 410 hard items. It gained 5.4 [2.5, 8.2] against E32 on 634 development items. | The sign depends on the state plan being replaced. The 8-bit ceiling does not by itself solve the problem. |

Sources are `experiments/E-0194/results.jsonl`, `read138.txt`, `read139u_FH.txt`, `read139u_FA.txt`, and `experiments/E-0198/log.md` at 01:33 and 02:31.

The most consequential result is r1659. At 5,760 cached tokens, before either arm had lowered anything, the 8-bit arm was already behind by 5.9 points. Among the 121 items both arms finished, both got every answer right. That makes the initial state behavior the immediate problem. The comparison does not establish the value of one allocation order over another.

The previous review’s proposed 8.54 MB arm at 16K was left unmeasured. That was a reasonable decision given the earlier natural loss of 4.4 points at 8K and the user’s objection to further allocation sweeps. It remains possible that an intermediate state budget wins. The better way to investigate that possibility now is to preserve the state behavior while varying precision (`E-0194/plan.md:1043`, partner p66).

Two promising explanations were also narrowed. Step 136 found no convincing preference for discarding superseded content rather than equally old valid content. Step 137’s corrected measurement attributed only 3.4–3.9% of the listed-fact signal to the state alone. The partner’s correction was applied and the next experiment stopped. These results weaken the case for allocating KV according to shared factual content, although they do not settle every kind of reasoning information (`r1504`, `r1505`, correction at 00:43).

## Why this direction is stronger now

The preceding three days supply the missing causal chain.

**December 24 established that particular heads matter.** Interventions in the real codec found that a small group of wider late-layer heads protected the transition into a valid answer. Transferring 17 heads changed the relevant log odds by +1.33, and removing them changed it by −1.39. An independently constructed A2 plan recovered much of the behavior (`E-0194`, r714 and r719).

**December 25 established that the behavior can be controlled separately from the widths.** A2F reached 82.6 natural accuracy by 8K against A2u’s 72.6. Moving the same forgetting dose to other heads reduced accuracy to 69.8. Even within the same layer and retention class, the destination mattered. Removing all residual noise from A2F yielded another 3.9 points [1.9, 6.2], which is evidence that precision can still matter once the behavior is chosen (`r1031`, `r1033`, `r1035`, step 80).

**December 26 established that timing changes the price.** Step 104 measured only 17% of the static state damage immediately after narrowing, rising to 67% after 1K–2K further tokens. Step 105 compared two actual orders. KV first cost 0.0277 nats against 0.0348 for state first, with essentially no difference after the widths met. There was no useful evidence for choosing a different order per text in that experiment (`r1159`, `r1175`).

That last observation is especially valuable. It suggests that much of the gain may come from **which memory is protected during the interval between successive downgrades**. It also supplies a strong simple rival. A fixed KV-first order already won the earlier replay. The new method must identify a case where a particular state group should go first and demonstrate why.

The original step 141 theory has already failed a useful test. Its retention formula predicted damage shares of .27/.67/.93/.99 against .17/.37/.49/.67 measured. Partner p70 also showed that damage to the protected group grows much more than the formula predicts. The researcher correctly dropped that prediction before using it to allocate anything (`plan.md:1132–1153`, `log.md` 02:48 and 03:11). The empirical order comparison should take its place.

### What the literature leaves open

The closest published work makes the proposed distinction important.

- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs](https://arxiv.org/abs/2611.38968) finds weakly super-additive errors and strong task dependence. This is a serious argument for the simpler alternative of independently choosing state and KV precision. A joint method needs to demonstrate the value of the timing decision even when simultaneous errors are nearly additive.
- [PM-KVQ](https://arxiv.org/abs/2505.18610) already supplies progressive KV quantization under a memory budget. Step 138 confirms that it is a credible competitor here.
- [DAMP](https://arxiv.org/abs/2608.27513) already uses decay-aware mixed precision for recurrent state. The project’s own prior searches k39 and k40 also identify prior work on retention bias, stronger protection for slow heads and error feedback.

I found no direct demonstration in these sources of choosing a useful retention behavior, preserving it across operating widths and using measured exchange costs to order state and KV downgrades together. That is a plausible contribution. Its value still depends on finding an exchange that improves on the simple policies.

## The cheapest decisive experiment

### First, use the replay already in flight

Read step 141’s individual windows and both switch locations separately. Its present comparison uses 32 non-benchmark texts, 8-bit state and 3-bit KV. It compares slow, fast and unprotected state groups with two KV choices. The control that leaves the first 14 blocks alone is important because the KV track found that old blocks can be unusually valuable.

There is one correction needed before interpreting the result as a price. The state action frees 2,621,440 bytes. The ten KV blocks free 2,539,520 bytes. `code/read141.py:41` compares raw KL, giving the KV action approximately a 3.2% advantage in bytes retained. Normalize each arm by its actual released bytes inside every paired bootstrap draw. No new generation is required.

The current replay can still establish which actions are promising under its own conditions. It cannot establish the ordering at the newly chosen operating point. Its state constants come from separate uniform-width maps, its KV action is 3→2, and it does not bring the two paths back to a common allocation. The user subsequently specified a 4-bit KV start (`code/mk141.py:1–20`, `process/goal_sources.md`, 03:23).

### Then test one real exchange

After the step 142 smoke verifies the retention and new-write gains, use the existing replay machinery for this comparison.

- Begin at 8-bit state + PW with the matched law and 4-bit KV.
- At the first binding point, lower either a group of unprotected state heads or an equal-byte set of KV blocks.
- At the next binding point, make the other downgrade. Keep the final allocation, starting state, text and subsequent schedule identical.
- Include the corresponding protected-head exchange as a mechanism control.
- Report paired integrated KL before the paths meet and the residual difference afterward. Use a common law-matched reference. Derive the schedule from calibration texts only and check the predicted order on separate texts.

The driver’s byte formulas make an exact exchange particularly convenient. Lowering 256 heads from 8 to 6 bits releases 1,048,576 bytes. Four 128-token KV blocks from 4 to 3 bits release the same amount, assuming the existing metadata and unchanged PW queue (`E-0194/code/mk141.py:8–17`, `E-0198/code/joint140h.py:28–34`). Verify the equality in the actual ledger before launching.

The most informative outcome would be cheaper state-first release outside the protected heads and cheaper KV-first release against those heads. That would give the allocator a reason to interleave the two memories. If KV first wins both comparisons across relevant horizons, keep the simple order. A complicated ranking would have little demonstrated value.

### Finally, spend generation on the surviving policy

Use the N4 panel as the fast implementation check and N8 as the primary next test of practical benefit. N4 has 175 puzzles and only 25 mathematics items. The largest recent state effects were in mathematics, and the estimated room for fixed-law precision in N4 is under two points (`plan.md`, steps 140 and 142). N4 alone could therefore give a misleading impression of how much is available.

Compare the resulting policy with:

- HX1017 throughout and KV 4→3→2 when full.
- PM-KVQ with the same state and charged budget.
- The matched-law state with a fixed KV-first order.

The third control tells the researcher whether the joint search itself earns anything beyond changing the state law. Retain the static row as a reference under the user’s 00:5x instruction. Use natural answers, paired items, the same seeds and the same per-item memory limits. Report how often each policy actually makes its first exchange. Establish peak packed memory separately before claiming a deployable fixed-memory result.

I would require at least a two-point natural accuracy gain with a paired interval above zero over the strongest simple policy before expanding to N16, plus evidence that the chosen order contributes beyond the matched-law control. A wide interval remains unresolved. If only the law helps, pursue the state contribution separately and retain the simpler dynamic KV policy.

The existing step 141 budget is 3 GPU-hours for replay and 6 for generation. I would reserve another roughly 2–4 GPU-hours for the matched-law exchange replay, then prioritize one generated comparison against reusable controls. This is an estimate from the current job sizes, contingent on the driver and available cards. A complete two-seed N8 comparison may extend beyond this review window.

## Where progress slowed

The main constraint is **carrying a known causal distinction into the next experiment**. The project has generated several good ideas. It repeatedly measured comparisons in which a change to the state’s behavior could outweigh the precision decision the experiment was intended to assess.

The December 25 intervention already demonstrated a roughly ten-point effect from changing forgetting at the same widths. Step 135, partner p66 and the 01:33 consultation all acknowledged that exact state was an unsuitable upper bound for natural accuracy. Nevertheless, the next joint comparison began with exact state, followed by an 8-bit start with its own behavior. The latter was a useful test of the user’s requested policy. Its loss has now made the need for matching explicit. The change that ends this cycle is to make the state law, verified write gains, actual first exchange, and counterfactual equal-byte action part of every allocation experiment’s specification.

The same issue affected execution in two concrete ways.

- **Superseded arms consumed resources.** The FP16-start step 139(a) continued after the user requested an 8-bit ceiling. Eight completed parts remained ungraded and eight running parts were stopped. The job ledger totals **2.78 GPU-hours** across r1616–r1636 excluding r1618, including work before the correction (`E-0194/jobs.jsonl`, `log.md` 02:25–02:41). The KV track also launched r16–r31 under the superseded 8-bit KV specification at 03:39 and cancelled them within a minute (`E-0198/log.md` 03:41). Both arose because an approved arm could still launch from an old specification. Put the current state ceiling, KV widths and experiment revision in a shared launch-time check.
- **The useful methodological test became ready late.** Four gs14 cards were reported free at 23:47 and again at 00:46 while the lead awaited the long-class comparison or a builder. Those snapshots do not establish continuous idle hours. The long comparison was legitimately useful, but the calibration replay did not depend on its outcome. Step 105 already supplied the order comparison and the user had requested a joint score in parallel on December 26. Prepare the paired exchange replay alongside generation whenever the next method depends on a memory trade. The move of eight pending N4 shards from Slurm to gs14 at 03:44 was appropriate (`E-0194/log.md:2848–2857`).

I found no other consequential missed evidence that changes the next decision. The corrections from p68 and p70, the KV track’s old-block evidence and the negative retrodiction were all applied promptly.

The strongest alternative remains **a fixed, behavior-preserving state with the best independent dynamic KV policy**. It has considerable support from both the literature and the current results. The equal-byte order experiment is the cheapest observation that could overturn it. It should be the next source of a method decision.

```review
direction: {next: "Combine steps 141 and 142. Hold state retention and new-write gain fixed across widths, then choose which equal-byte downgrade to postpone by measuring the loss difference between two orders that reach the same allocation. Generate the surviving rule on N4 and N8.", why: "The 8-bit state already loses before memory fills. State behavior must be separated from precision before a joint price is meaningful. Earlier replay shows that the interval between downgrades can determine the winning order.", evidence: "E-0194 r1035 targeted forgetting +12.8 points over moved dose, r1159 damage share .17 to .67, r1175 KV-first .0277 versus state-first .0348, r1501 exact state -9.6 points, r1618 progressive KV versus PM-KVQ +0.8 [-0.9,2.5], r1659 8-bit start -7.8 with -5.9 before lowering, plan.md steps 141-142.", test: "From matched-law 8-bit + PW and 4-bit KV, compare releasing 1,048,576 bytes by lowering 256 unprotected state heads 8 to 6 or four KV blocks 4 to 3. Make the opposite release at the next pressure point. Repeat with protected heads, check the predicted order on separate calibration texts, then compare natural accuracy with fixed KV-first, HX1017 plus progressive KV and PM-KVQ at the same cap.", cost: "Normalize existing replay without GPU work. Estimate 2-4 additional GPU-hours for paired replay, about 6 GPU-hours for an initial generated arm using existing controls. Full two-seed N8 may take longer.", decide: "If the preferred order changes by head group or horizon and predicts held-out replay, deploy the measured ordering. Expand if natural accuracy gains at least two points with a paired interval above zero over the strongest simple policy and the ordering adds value beyond law matching. If KV-first dominates, retain independent dynamic KV and the fixed state. If only matching helps, credit the state law separately. Wide intervals remain open."}
blockers:
  - {claim: "Step 141 P4 currently compares raw damage for unequal released bytes and therefore cannot directly decide its stated per-byte ranking.", evidence: "E-0194/code/mk141.py:17 releases 2,621,440 state bytes versus 10 x 253,952 = 2,539,520 KV bytes. E-0194/code/read141.py:41 subtracts unnormalized mean KL.", fix: "Divide each action's damage by its actual released bytes inside every paired bootstrap draw, retain the raw comparison as a diagnostic, and use exactly matched releases for the next exchange replay."}
```