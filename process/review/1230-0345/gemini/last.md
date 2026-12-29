# Research review 1229-2145 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-29 21:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1229-2145 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Test opposite feasible orders of the same state and KV cuts around X's late counter recall loss at .50, preserving the cap, final widths and reach.
- why: The current price ranks heads well but does not explicitly compare the lasting consequences of different cut orders. Distant KV recall loss and persistent state damage make that joint decision worth testing now, within the user's existing scope.
- evidence: E-0194 ideas/i4/codex/answer.md:62–66; step 256 r3518–r3525 clean state removes 80% of late damage and clean KV 1%; r3584–r3593 X leads the strongest fixed-state progressive rival by 11.1 and 7.7 points; partner/p130.md and p131.md show 280 versus 145 late recall errors, 81 excess before minimum KV and 54 afterward; sched179.py solve; goal_sources.md 12-29 17:00.
- test: CPU-verify state-earlier and KV-earlier schedules against X. Replay identical prefixes and compare old-value logits during and after width convergence, then run the two schedules on the same 100 counter texts. Freeze one fewer new recall error per 100 matched accesses in lines 261–375 as the proposed worthwhile gain, with missing lines and whole-task correctness alongside.; cost: About 0.9 GPU-h for both natural arms using r3584's observed runtime, plus an estimated 1–2 GPU-h for the initial paired replay. Schedule construction and ledger checks need no GPU.
- decide: If a meaningful recall gain survives convergence, develop and validate a history-aware exchange search against X and a uniform KV-price adjustment. If it lasts only while widths differ, recalibrate the exchange rate first. If both directions exclude a worthwhile gain, park ordering for this setting and prioritize the budget-feasible positional oracle once authorized. Resolve an inconclusive result with one stronger comparison.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Test whether changing the order of state and KV cuts preserves more information than X at the same memory and reach.** Start with the existing counter task at .50. This is the strongest opportunity to improve the search within the user's current scope, and it can proceed while the two questions awaiting the user remain open.

The project now has evidence for both sides of a genuinely joint decision.

- Lowering KV precision damages retrieval of older values. Spending state bytes to protect KV could prevent that.
- Lowering state precision can leave damage that persists after precision is restored. Spending those state bytes too early could make matters worse.

X prices individual cuts by their estimated damage per byte freed now. It averages calibration positions and commits greedily. It has no explicit comparison of the consequences of taking two otherwise necessary cuts in opposite orders. That comparison is especially important because KV grows and state does not (`experiments/E-0194/code/sched179.py`, `prices` and `solve`).

The opportunity was already identified in `ideas/i4/codex/answer.md:62–66`. The researcher read that answer at 15:23. Its condition for proceeding, demonstrated content loss under X, was subsequently met. **The missing step is to act on that evidence.**

#### What changed in six hours

The last review's chosen direction was productive. It established a substantially better way to investigate allocation, although its original benchmark failed.

| Test | Finding | Consequence |
|---|---|---|
| Step 266, r3556–r3562 | Uncompressed belief tracking scored 33.4%, below the 50% reference gate. | Correctly dropped as a verdict task. |
| Step 267, r3563–r3566 | X beat shuffled state heads by 4.0 [2.9, 5.2] points. X versus PM-KVQ was +1.3 [−1.9, 4.6]. | Suggestive evidence only. The failed reference gate prevents a conclusion about allocation. |
| Step 268, r3567–r3574 | On interleaved counters, changing KV from 4 to 2 bits added 7.8 [6.1, 9.8] new recall errors per 100 matched accesses over 32 lines back. Eight-bit state versus uncompressed added approximately zero there. | A measurable loss of old content, separate from reaching the end. |
| Step 268, r3572 | The forgetting recipe reduced correct lines from 70.6% to 49.5%, added 4.9 [3.5, 6.4] distant recall errors per 100 and reduced natural endings from 97% to 52%. | Keep the recipe out. Its benefit on maths does not generalize here. This was a bundled intervention, so individual forgetting parameters remain unidentified. |
| Steps 269b/c, r3584–r3593 | X beat all four progressive KV rivals at both settled caps, including fixed GGA+PW at mean 4, 5 and 6 bits. | The joint method protects actual content on this diagnostic. There is now a meaningful incumbent to improve. |
| Step 270, r3583 | Published Countdown reference accuracy 33%, natural endings 76%. | Correctly dropped. Published confirmation remains open. |

Sources are `E-0194/log.md`, 15:59–17:31, `grade267f.txt`, `grade269b.txt`, `pair269_part1.txt` and `grade270_A.txt`.

The strongest result is the comparison against the mean-five-bit GGA+PW rival.

| Counter result | .50 | .60 |
|---|---:|---:|
| X, required lines correct | 63.3% | 70.6% |
| Best fixed-state progressive rival | 52.2% | 62.9% |
| Paired advantage | +11.1 [8.7, 13.4] | +7.7 [5.1, 10.6] |
| Advantage inside the designated common window | +9.0 [5.7, 12.3] | +11.5 [8.0, 15.2] |
| Difference in new recall errors per 100 matched accesses | −1.81 [−2.39, −1.24] | −2.28 [−2.98, −1.64] |

At .50, X reaches 6,285 tokens against that rival's 5,389. Much of the whole-task advantage therefore still comes from reach. At .60 their natural ending rates are 95% and 93%, and X matches the 70.6% reference with eight-bit state and four-bit KV. That is a valuable confirmation, with little demonstrated room for further improvement at .60.

These are 100 internally generated development examples, one sample per example, one model and ledger memory. They establish neither general benchmark superiority nor equal measured peak memory. The comparison is against the project's ports. [PM-KVQ's published method](https://arxiv.org/html/2505.18610v1) also includes block sensitivity and positional calibration, so the distinction matters.

#### Where the remaining opportunity lies

The two most informative analyses of the afternoon are `partner/p130.md` and `partner/p131.md`.

At .50, X and the unlowered reference have the following new recall errors on accesses where both had maintained the relevant counter correctly.

| Lines | X | Reference | Excess |
|---|---:|---:|---:|
| 1–115 | 67 | 77 | −10 |
| 116–260 | 241 | 188 | 53 |
| 261–375 | 280 | 145 | 135 |

The last interval contains 5,040 matched accesses. Its excess is **2.68 errors per 100**. Of those 135 excess errors, 81 occur before X finishes lowering every KV unit to two bits at generated token 5,645. Another 54 occur afterward.

This separation changes the research question. Before that boundary, the scheduler can still exchange state and KV precision. After it, any benefit of a different earlier order that survives convergence to identical widths is evidence that the history of allocation matters.

There is also a hard limitation. Of 3,081 missing correct lines relative to the reference, 2,056 occur in lines 376–420, beyond normal reach. A different ordering of the same minimum widths cannot recover that capacity. Judge the proposed mechanism on the recoverable portion, and retain whole-task correctness as the practical verdict.

#### The cheapest decisive comparison

#### 1. Construct two schedules on the CPU

Use `mk269b.py`, `sched179.py` and `verify179.py` with the saved 32-text prices.

Starting from X, select a contiguous interval of its actual mixed state and KV cuts preceding the late recall loss. Construct two orders over the same cuts.

- **State earlier** advances the cheapest remaining state reductions and delays the KV reductions.
- **KV earlier** does the reverse.

Preserve the order within each head, the codec, correction, signs, exact window and cap. Recompute each cut at its first necessary overflow. Require the two schedules to converge to the same width vector and have the same final reach as X. Check the full ledger and print the actual width differences before launching.

Choose the interval by the largest feasible separation in KV precision over time that reconverges before the all-two-bit boundary, without looking at correctness. If there is no meaningful feasible separation, that is already a useful result about the search space.

#### 2. Measure the consequence on identical prefixes

Use a small set of counter traces with known earlier values. Replay X and both orders on identical tokens. Record the log probability of the previously written value, the margin against competing values, and next-token KL.

Separate three periods.

- Before the schedules diverge, predictions should agree to the engine's reproducibility floor.
- While widths differ, the comparison measures the immediate state–KV tradeoff.
- After widths coincide, any persistent difference measures the consequence of the earlier order.

Use the restoration machinery of step 256 on a few decisive prefixes if the last difference is appreciable. Restoring state and KV separately distinguishes the memory carrying the damage.

This is a stronger causal comparison than simply multiplying all KV prices. A multiplier is a useful simple rival if the immediate tradeoff proves to be the explanation.

#### 3. Run the natural generation comparison

Reuse r3584 as X and run the two new schedules on the same 100 examples. The observed cost of r3584 was 0.429 GPU-h (`jobs.jsonl`). Two comparable arms should cost about **0.9 GPU-h**, plus the prefix experiment, for which I would budget 1–2 GPU-h initially.

Freeze the decision before reading outputs. I propose one fewer new recall error per 100 matched accesses in lines 261–375 as the minimum worthwhile effect, approximately 37% of the observed excess. Bootstrap by text and account for the two comparisons. Report missing lines, operation errors, natural endings and required-line correctness beside recall. Matched accesses alone can select different surviving histories across arms.

- **If one order improves recall and the advantage persists after reconvergence**, build a search that compares the cumulative predicted loss of alternative feasible cut orders, including their subsequent state error. Test that prediction against X and a uniform KV-price adjustment on untouched traces before using it.
- **If the advantage exists only while widths differ**, estimate the state–KV exchange rate from the controlled forks. A simple recalibration may be sufficient. Require a more elaborate score to beat it.
- **If neither direction improves X and the upper bound excludes the proposed minimum**, park this ordering mechanism for the tested setting. If uncertain, buy one larger feasible separation or independent sample.

A winner must subsequently survive the settled .60 comparison and the original maths and puzzle tasks separately. Keep the existing fixed GGA+PW rivals in the table. Do not fit a scheduler to counter correctness.

#### Why this direction now

The preceding three days explain why another calibration score is a weaker first purchase.

**December 26–27 established that the memories do different jobs.** Step 137, r1505, attributed about 93% of the margin change from exchanging a listed fact to KV and approximately 7% to state. In step 164, cheap state reductions were consistently preferable to the second KV reduction, whereas the first KV reduction was substantially harder to price correctly. In f164h, r2711, expensive and cheap KV heads were ordered correctly in all 64 contrasts, but a fixed ranking made the same choices (`exch164.txt`, `exch164_rule.txt`, `log.md`, 12-27 20:54 and 12-28 00:18).

That record says the unresolved problem is more likely to be **when to exchange the two stores** than discovering another ranking of the obvious heads. The older codec and fixed-text endpoint limit how far that conclusion transfers.

**December 28 demonstrated the limits of changing the state alone.** At N8 .50 X scored 58.2% against 45.5% for the strongest fixed GGA+PW progressive rival. At .60 the corresponding difference was only +4.5 [−1.2, 10.2]. Early two-bit slow heads improved maths while damaging puzzles. Restoring precision for the answer failed against simple prompt choices at longer lengths (`RESEARCH.md`, r3185–r3219, r3285–r3325, r3463–r3470).

**December 29 supplied evidence for a history effect.** After a temporary 128-token two-bit state intervention, restoring clean state removed 80% [79, 81] of late damage, whereas restoring clean KV removed 1% [−1, 2] at lag 1,536–2,048 (step 256, r3518–r3525, `read256.txt`). That result concerned an artificial intervention on reasoning traces. It does not establish that actual X exchanges have the same effect. The counter comparison finally supplies a way to find out.

The user's latest direction at 17:00 is decisive here. The aim is a demonstrably better score, method or solution. Showing that X beats existing baselines is insufficient (`process/goal_sources.md`, 12-29 17:00–17:0x).

#### Comparison with the other directions

**Continuing the need-weighted score.** Step 271 demonstrated that withholding old context identifies recall-heavy tokens. It did not establish that weighting those tokens improves allocation. The implemented gradient gave squared weights and cross-token terms. The intended weighted Fisher calculation remains untested. The observed queue overlap of 90–93% missed the frozen rejection criterion, and p131 subsequently found a repeatable shift toward protecting KV in 67 of 70 overlapping four-text subsets. Its magnitude was only 0.35 percentage points of freed bytes (`price271b.txt`, `partner/p130.md`, `partner/p131.md`, log 18:13 and 18:56).

Setting aside a full calibration run is reasonable. The size of the shift alone cannot establish that its accuracy effect is negligible, particularly around sensitive heads. The proposed larger controlled exchange tests whether moving in that direction helps at all. If it does, the cheapest observation that would revive the weighted score is a within-text permutation control using the intended weighting, followed by comparison against a uniform shift of the same size.

**The strongest alternative is selective KV protection by token position.** It follows directly from the distant-recall loss. The CPU accounting in `feas272.py` and the log at 18:56 substantially improves its case. X's available bytes above minimum KV can hold 16 full four-bit blocks at generated token 3,500 and 10 at 4,250, against approximately eight or nine blocks containing current counter values. At 5,000 only five blocks fit, and by 5,645 none do without additional state cuts.

The cheapest meaningful observation, once the user permits this stage, is a budget-feasible oracle that protects live-value blocks against a matched random choice, measuring distant recall before the floor. That would establish how much position selection could return. A gain requiring further state reductions would still need the exchange analysis recommended above. The user explicitly deferred token-position search on December 27 at 19:29–19:31. Waiting for permission on that direction is appropriate.

**Published task discovery should continue alongside the experiment.** The failed reference gates and the 19:48 review of alternatives provide a reasonable explanation for the absence of a confirmation task. Another broad benchmark sweep is unlikely to answer which allocation decision X gets wrong. Use a small reference screen for published tasks requiring retrieval of previously generated intermediate values. Keep counters explicitly diagnostic until the user resolves the evaluation choice.

#### What slowed progress and what to change

The main constraint was **the transition from finding a mechanism to testing a different decision**. There was no shortage of ideas.

1. **A useful proposal was read but its condition was not revisited.** The i4 exchange proposal waited for evidence that X loses content. Steps 268–269 and p130 supplied it. The work instead moved from the weighted score to token positions and then to waiting. The logs at 19:48 and 20:46 report all eight gs14 cards free since 18:46. That is two hours by the last documented check, or 16 available card-hours, with no evidence that a ready job was withheld. The missed opportunity was preparing the next comparison. Add a short list of conditional experiments to the active plan, each with the observation that activates it. Revisit those conditions when a result is read.

2. **The development comparison was bought twice in part.** The .639 and .55 X/N runs consumed about 1.19 GPU-h together (r3575, r3576, r3578, r3579). They supplied useful mechanism evidence, but the settled .50/.60 comparison and fixed GGA+PW rivals then had to be run separately. The user's immediate clarification at 17:0x fixed this. Put the settled caps and rival matrix in the task generator's default comparison specification. Additional caps should answer an explicitly different question.

3. **The price experiment spent roughly 3.94 GPU-h before confirming the mathematical weighting and runtime.** The slow Python row loop was subsequently replaced, reducing 870 seconds per text to 185 seconds in r3608. That is real progress. The fast implementation remains a screening tool pending stronger verification of state-only choices (`cmp271f.txt`, log 18:13, p131). Before the next price batch, require a single-text timing and a small numerical example checking the intended estimator against direct calculation. This would have exposed both the cost and the squared-weight issue before launching eight parts.

Launching step 267 before the reference gate cost approximately 1.86 GPU-h across r3563–r3566. It yielded useful secondary evidence and was a deliberate latency tradeoff while cards were free. I would retain that option for inexpensive pilots, while preparing an independent fallback rather than committing all dependent arms when the reference is uncertain.

I found no evidence that a running experiment violates a constraint. The outstanding decisions concern the next research direction. The exchange test is available within the existing one-text, head-level scope, with no change of benchmark policy or codec required.

## D2 (direction)
- next: Run the unblocked head-level state-vs-KV exchange sweep (lambda_KV in {0.25, 2.0, 4.0, 8.0}) inside X's queue on counters .50 immediately, and prepare the joint (state-head x KV token-block) oracle ceiling on counters .50 to launch as soon as the user approves opening the token-position stage
- why: X still makes +135 excess late recall errors at counters .50 (280 vs Z's 145 in lines 261-375); Step 271b shifted state's freed-byte share by only +0.35 pp so it never tested whether rebalancing state vs KV at head level helps, while 8 gs14 GPUs sat idle for 3 hours waiting on user sign-off for token-position
- evidence: grade269b.txt (X .50 63.3 vs best rival 52.2, .60 70.6 = Z); p130.md (lines 261-375: X 280 vs Z 145 of 5,040); p131.md (81 excess errors before token 5,645, 54 after; +0.35 pp state shift); feas272.py (28->5 4-bit blocks available vs 6.3-8.6 live); log.md 18:46-21:45 (idle); decisions.jsonl:278 (D2 exchange skipped)
- test: Four equal-cap (.50) arms on the 100 counters items varying lambda_KV in {0.25, 2.0, 4.0, 8.0} in X's queue, graded by grade269b.py (whole right + matched recall errors in lines 261-375, before/after KV floor); followed upon user approval by the oracle live-block 4-bit KV ceiling at .50 (first under X's state schedule, then with extra state cuts past token 5,645); cost: ~0.8 GPU-h (~15 min on 4 gs14 GPUs) for the lambda_KV sweep; ~0.5-1.0 GPU-h for the conditional token-block oracle ceiling
- decide: if any lambda_KV > 1 cuts late matched recall errors in lines 261-375 by >= 25% (paired CI off 0) without losing reach or format then derive a label-free state-vs-KV exchange calibration and test it against X on counters and N4/N8/N16; otherwise head-level allocation is closed on content—use the numbers to get user sign-off and run the joint (state-head x KV token-block) oracle ceiling, locking X for Charter deliverables only if that ceiling recovers < 50% of the 135 excess errors

### D2: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Break the 3-hour GPU stall immediately by running the missing head-level exchange-rate ceiling on `counters .50` (`λ_KV ∈ {0.25, 2.0, 4.0, 8.0}` inside `X`'s queue; ~0.8 GPU-h, ~15 min on `gs14`, no user permission needed), and prepare the joint `(state-head × KV token-block)` oracle ceiling on `counters .50` to launch the moment the user lifts the pause on token-position allocation.**

#### Why this is the best way forward

In the last six hours, the project achieved a genuine breakthrough: on interleaved counters (`Step 268–269c`, `r3567–r3593`), content fidelity is finally separated from thinking termination. `X` beats all four PM-KVQ baselines at both settled caps (`.50`: `+11.1 [8.7, 13.4]`; `.60`: `+7.7 [5.1, 10.6]`), and the forgetting recipe is cleanly ruled out (`-21.2 [-25.2, -17.3]` vs uncut `Z`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5716-L5720)).

However, the user's 17:00 directive is explicit: showing `X` beats baselines does not finish the work—the goal is a **better score, method, or solution tested against `X`** ([goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L446)). Right now `X` has zero room at `.60` (`70.6% = Z`), and at `.50` (`63.3%` vs `Z` `70.6%`) its recoverable content loss inside reach is **+135 excess matched recall errors in lines 261–375** (`280` vs `Z`'s `145` of `5,040` accesses, `69` of them >32 lines back; [p130.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p130.md#L5-L11)).

Running the `λ_KV` exchange-rate sweep *now* is the cheapest decisive bridge between the head-level regime and the deferred token-position stage:
1. **`Step 271b` did not close head-level allocation.** Weighting tokens by old-content need (`NEED` vs `ONES`, `r3595–r3602`) moved state's share of freed bytes by only **`+0.35 pp`** (`18.78% → 19.14%`; [feas272.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/feas272.py#L27), [p131.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p131.md#L7)). It never tested whether *shifting the state-vs-KV exchange rate* (`k = 1`, calibrated only on fixed-text prose KL in Step 164) to protect KV longer at the expense of extra state cuts reduces X's `+135` late recall errors. That opposing-schedule test was part of the `D2` direction chosen at 15:50 ([decisions.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/decisions.jsonl#L278)) and was skipped.
2. **Each outcome immediately resolves what to do next:**
   - **If a KV-favoring multiplier (`λ_KV > 1`) beats `X` on `counters .50`** (cutting late matched recall errors in lines 261–375 by ≥25% with CI off 0 and without losing reach or format): then `X`'s cross-memory exchange rate (`state` vs `KV`) is systematically miscalibrated for long-output recall, giving an immediate **head-level** method improvement inside the current scope (no stage change required).
   - **If no `λ_KV` beats `X`** (because cutting more state breaks format/course like `D`/`Xs`, or all 64 KV heads still hit 2-bit before recall errors stop): then head-level allocation is empirically closed on content as well as on MATH/ZebraLogic, giving the user a decisive, number-backed reason to unlock the **token-position KV + state** stage.

#### Comparison with continuing and with the strongest alternatives

- **Continuing the current course (waiting idle for the user's reply, then jumping straight to token-position):** Leaves 8 `gs14` GPUs idle (already **3.0 hours / 24 GPU-h** lost from `18:46` to `21:45`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5778-L5780)) and asks the user to open a new stage without first proving that head-level state-vs-KV rebalancing cannot recover the `.50` recall deficit.
- **Alternative 1 (inside): Re-running `Step 271b` with `p130`/`p131`'s corrected `sqrt(m)` weighting + drawn labels + permutation control.** Inferior: the *stronger* squared tilt in `271b` moved state's freed-byte share by only `+0.35 pp` ([price271b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/price271b.txt#L2-L8)); `sqrt(m)` lies strictly closer to uniform `ONES`. Sweeping `λ_KV` directly tests the entire exchange-rate lever in `0.8 GPU-h` instead of spending another multi-GPU pricing pass on a `<0.35 pp` shift.
- **Alternative 2 (Charter deliverables now: packed shared-slab peak VRAM, fresh held-out items, Qwen3.5-9B):** Premature under the user's 17:00 directive ("find a better score/method than `X`"). Worth taking *only* if both the `λ_KV` sweep and the token-position ceiling show no headroom over `X`.
- **Strongest unmeasured alternative — Joint `(state-head × KV token-block)` allocation:**
  - *Why it is structurally the strongest candidate if `λ_KV` fails:* On `counters .50`, `feas272.py` shows that under `X`'s own state schedule, the bytes `X` spends holding *some KV heads* at 4-bit across *all* blocks would instead hold **28 / 22 / 16 / 10 / 5 / 0 whole 128-token blocks** at 4-bit at generated tokens `2,000 / 2,750 / 3,500 / 4,250 / 5,000 / 5,750`, while only **6.3–8.6 blocks** (max 12) hold live counter values ([feas272.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/feas272.py#L18-L21), [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5777)). Crucially, `p131` showed that **54 of 135 excess errors occur *after* token 5,645**, when `X`'s KV budget hits all-2-bit ([p131.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p131.md#L12-L16)). Protecting those ~8 live blocks past token `5,645` requires trading state bytes for *specific KV blocks*—a genuinely joint `(state-head × KV-block)` allocation problem that neither PM-KVQ (whole layers, fixed state), GGA+PW (static state), nor BreadthKV (eviction, uniform KV width, no state; [2610.05685.md](file:///login2-data/leesangjun/SJ/actquant/rloop/knowledge/literature/2610.05685.md)) solves.
  - *Cheapest observation that changes the choice (~0.5–1.0 GPU-h, once user approves lifting the 12-27 19:31 pause):* An **oracle block-protection ceiling** on `counters .50` (holding live-counter blocks at 4-bit, dead blocks at 2-bit, first under `X`'s state schedule and then with extra state cuts past token `5,645`). If it fails to recover ≥50% of `X`'s `135` excess late recall errors, token-position KV is not worth building and `X` should be locked for Charter deliverables.

---

#### Progress

#### Last six hours (15:45 → 21:45) and what the 15:45 chosen direction (`D1 D2`) established

| Step / Runs | Established toward the goal | Left open / Never tested |
|---|---|---|
| **Steps 266 & 270** (`r3556–r3562`, `r3583`; [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5691-L5700), [L5743](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5743)) | Both published LongProc 8K tasks failed the uncompressed 4B reference gate (`ToM tracking`: `33.4%` vs `50%`; `countdown`: `33%` vs `70%`, `76%` end vs `90%`) and were properly dropped. | A published long-output content task that Qwen3.5-4B passes without thinking. |
| **Step 268** (`r3567–r3574`; [mk268.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/mk268.py), [p129.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p129.md)) | **First clean content-loss benchmark (`interleaved counters`, 100 items, 420 lines, ~7,031 tokens).** Reference `A` passed (`100%` end, `72.1%` right, `2.80` slips/100). Plain 8-bit state (`Z` `70.6%`) loses nothing (`+0.03 [-0.19, 0.24]`). **KV 2-bit (`Y` `46.5%`) destroys far-lag recall** (`+7.8 [6.1, 9.8]` new errors/100 >32 lines back). **2-bit state (`D` `4.5%`) breaks format** (`86%` lines missing). **Forgetting recipe (`F` `49.5%`) loses `-21.2 [-25.2, -17.3]` pp** and ends less (`52%` vs `97%`), settling the user's 15:2x generality question: forgetting stays out. | Own synthetic diagnostic only; needs published confirmation before paper claims. |
| **Steps 269, 269b, 269c** (`r3575–r3593`; [grade269b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/grade269b.txt)) | **`X` beats all four PM-KVQ baselines on content at both settled caps:** `.50` `63.3%` vs best rival (`GGA+PW 5-bit + PM-KVQ`) `52.2%` (`+11.1 [8.7, 13.4]`; within-reach late window `+9.0 [5.7, 12.3]`; new errors `-1.81 [-2.39, -1.24]`); `.60` `70.6%` (= uncut `Z`) vs `62.9%` (`+7.7 [5.1, 10.6]`; late window `+11.5 [8.0, 15.2]`). Shuffled state heads (`Xs`) collapse (`-25.9` / `-36.8 pp`). | **Never tested (from 15:45 `D2`):** opposing state-favoring vs KV-favoring schedules at equal memory (`.50`) to test whether `X`'s `+135` late recall errors are recoverable at head level. |
| **Step 271 & `price271f.py`** (`r3594–r3608`; [price271b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/price271b.txt), [p130.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p130.md), [p131.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p131.md)) | Need-weight `m_t` passed its 5× check (`5.6×` per token on far counter reads), but moved state's share of freed bytes by only `+0.35 pp` (`18.78% → 19.14%`), rank corr `0.974` state / `0.956` KV. Pricing code sped up **4.7×** (`870s → 185s`/text). | Whether a direct `λ_KV` sweep (beyond `+0.35 pp`) or token-block KV precision recovers the `.50` recall loss. |

#### Three-day arc and root cause of stalling

Over 12-26 → 12-29, the project moved from hand orders to `X` (`Step 179`), proved all fixed-text head-level prices agree with `X` at `ρ = 0.95–0.99`, closed early-2-bit cutting (`Steps 251–254`) and KV fossil error (`Step 256`), and today finally broke the `right ≈ ended` confound (`Steps 268–269c`).

The **root cause** holding progress back now has two parts:
1. **Structural granularity mismatch:** Head-level KV quantization must hold *every* token of a KV head at 4-bit or drop *every* token to 2-bit. That forces all 64 KV units to 2-bit by token `5,645` at `.50`, making `54/135` excess recall errors unreachable without either cutting more state or allocating KV precision by **token block**.
2. **Process stall at a stage boundary:** Instead of running the unblocked `0.8 GPU-h` `λ_KV` exchange-rate ceiling already agreed in `1229-1545`, the project went completely idle for 3 hours waiting on user sign-off for the deferred token-position stage.

---

#### Lost GPU Time, Work Bought Twice, and One Fix

All run durations below are from [jobs.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/jobs.jsonl#L15197-L15436):

1. **1.86 GPU-h spent on `Step 267` (`r3563–r3566`: `0.32 + 0.45 + 0.64 + 0.45` h) before `Step 266`'s reference gate (`r3556`) finished:** Launched at `15:51` to fill free GPUs; 8 minutes later (`15:59`), `r3556` failed the reference gate (`33.4% < 50%`) and the task was dropped.
2. **1.19–2.00 GPU-h spent on ad-hoc caps in `Step 269` (`r3575–r3582`: `2.00` h total, of which `1.19` h for `XE/NE/XT/NT` was directly re-run as `Step 269b`, `r3584–r3587`, `1.15` h):** `mk269.py` used unrequested caps (`.639`, `.55`) and omitted the user's `GGA+PW 4/5/6 + PM-KVQ` baselines, requiring `Step 269b/c` after the user's 17:0x correction.
3. **3.95 GPU-h on slow, unintended squared-weight `Step 271b` (`r3595–r3602`: `0.48–0.52` h each):** Ran at 30% GPU utilization on `price103`'s Python loop (`870s`/text) while squaring token weights before summing ([p130.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p130.md#L13)); `price271f.py` cut runtime 4.7× only afterward.
4. **24 GPU-h of idle `gs14` capacity (`18:46 → 21:45`, 8 GPUs × 3 h):** No unblocked diagnostic (`λ_KV` sweep) was queued behind `Step 271b`.

**The one change that ends the first three:** Extend `setcheck.py` / `send.sh` so every new task spec is checked against `settings.json` (rejecting non-settled caps unless explicitly flagged, requiring `GGA+PW 4/5/6 + PM-KVQ` in every contest, and blocking downstream contest launches until the task's reference-gate run ID is recorded as `PASS`), and require a 1-text timing + formula check before any multi-GPU pricing fan-out.

---

#### Material Uncertainties

- **Single synthetic content task:** All content-fidelity results (`Steps 268–269c`) are on one self-written task (`counters`, 100 items, 1 seed, 4B model, non-thinking); no published 4K–8K content task has passed the 4B reference gate yet.
- **Reach still contributes to whole-line right at `.50`:** Every arm hits full memory before line 420 (`X` holds `6,285` of `~7,031` tokens), so any `.50` test must judge content primarily by **matched late recall errors in lines 261–375** alongside whole-line right.
- **User permission boundary:** Opening the token-position stage requires the user's yes (`12-27 19:31` deferral); `Step A` (`λ_KV` sweep) does not.
- **Charter deliverables remain open:** Measured packed peak VRAM, fresh held-out items, and Qwen3.5-9B transfer have not started.

## D3 (direction)
- next: Run X against X with its 64 KV units shuffled (K among K, V among V; same widths, times, bytes; state part untouched) on the 100 counter texts at .50 and .60, and compute the no-GPU ledger table of the state's byte leverage at N4, N8, N16; bring both to the user in place of the two open questions
- why: A better head-level order has at most about 2 points left on the counters (X = nothing cut at .60; at .50 two thirds of the loss is reach, identical for every price); KV is over 80 % of freed bytes and carries the content loss, yet only the state's ranking has a shuffle control; the result either gives the score search a KV target or opens the token stage on evidence
- evidence: grade269b.txt (X 63.3 / 70.6, nothing cut 70.6); price271b.txt (holds 6284 in every row, state share 15 to 19 %); p130 (2,056 of 3,081 missing lines beyond reach); p131 and feas272.py (at most 81 of 135 late errors); log 16:47 (KV 2 bit +7.8 [6.1, 9.8] far, 8-bit state loses nothing); r3581, r3582 (state shuffle only); sched179.py:15 (block 1.114 / 0.590 MB); log 12-28 07:25 (state frees 7.6 MB)
- test: X - X(KV shuffled) on new recall errors at matched accesses and whole right, grade269b.py as frozen, caps .60 (decisive) and .50; cost: about 2 GPU-h, under 40 min wall; 0 GPU-h for the ledger table
- decide: if X is better with lower end > 0 on new recall errors then split the gain by K against V and by layer and test X's KV price against a plain layer order; otherwise tell the user that KV at head level is a byte count and ask to open the token stage with the ledger table and the feas272 budget

### D3: the reviewer's whole analysis (read it all before choosing)

#### Research review 1229-2145

#### Recommendation

**Stop waiting for the user's two answers. Run the one control at the user's open layer/head level that the content task has never had: X with its 64 KV units shuffled, with the state part untouched.** Alongside it, put a no-GPU byte table in front of the user in place of the two open questions.

**Why this, now**

- **A better head-level order has almost nothing left to win on the counters.**
  - At .60, X equals nothing cut (70.6 against 70.6, `grade269b.txt`).
  - At .50, X trails nothing cut by 7.3 points (63.3 against 70.6). Reach accounts for 2,056 of the 3,081 missing right lines (p130).
  - Every price holds the same 6,284 tokens (`price271b.txt`, every row), so no ordering can move reach.
  - What is left inside reach is 135 excess first errors in lines 261 to 375, of which a perfect choice of token blocks wins at most 81 (p131, `feas272.py`).
- **The state's ranking is credited; the KV's is not.** The shuffle arms (XP, XQ, S) permute state heads only. I found no arm in the log since 15:43, or in `plan.md`, that shuffles the KV units on a content task.
- **The KV is where the bytes and the content loss are.** State is 15 to 19 % of freed bytes (`price271b.txt`). A 2-bit KV costs 24 points at an 8-bit state, while an 8-bit state costs nothing (step 268, log 16:47).
- **The only prior is from the wrong instrument.** CHARTER §1.1 says "KV layout at fixed state is neutral (p22)", measured on items where right = ended.

**The test**

- **Arms:** X against X with KV units permuted, K among K and V among V, same widths, times and bytes. Same 100 counter texts, caps .50 and .60.
- **Reading:** `grade269b.py` as frozen: whole right, and new recall errors on matched accesses, over 32 lines back.
- **Most informative cap:** .60, because at .50 every KV unit ends at 2 bit whatever the order.
- **Cost:** about 2 GPU-h, four arms at 0.5 h, under 40 minutes of wall time. The shuffle code exists for the state.

**What each outcome changes**

| Outcome | Meaning | Next |
|---|---|---|
| X better, lower end > 0 on new recall errors | The KV price carries content | Split the gain by K against V and by layer. Test X's KV price against a plain layer order. A better score has its target on the KV side. |
| Level | At head level the KV is a byte count; only when and where in the text bytes are spent can matter | Take this and the byte table to the user. The token stage is then opened on evidence, as their own next stage. |

**The byte table (0 GPU-h, my arithmetic, to be recomputed from the ledger)**

From `sched179.py:15`, a 128-token block costs 1.114 MB at 4 bit and 0.590 MB at 2 bit. Lowering the state from 8 bit to its floor frees 7.6 MB (log 12-28 07:25), which is about 13 two-bit blocks or 1,650 tokens of reach, a constant.

| Class | State's freed bytes as share of uncompressed memory | Reach bonus as share of length |
|---|---|---|
| N4 | about 11 % | about 32 % |
| N8 | about 6 % | about 13 % |
| N16 | about 3 % | about 7 % |

The memory totals assume a 14.6 MB 8-bit state and an 8.4 MB window (RESEARCH.md Queue, 12-28 entries).

- This would explain why the joint lead is reach (c177) and why goal part (b) fails at N16 (RESEARCH.md Now).
- If it holds, the joint method's leverage beyond 8K is KV allocation by construction. That is the fact the user needs to rule on the token stage.

**Against continuing as is.** The current course is to wait (log 20:46), so nothing is learned. Both pending questions can be informed by runs that need no permission.

**Against the strongest alternative, the token-position ceiling.**
- It needs the user's word (goal_sources 12-27 19:31).
- Its own budget caps it at 81 errors of 5,040 accesses at .50, and at nothing at .60.
- The cheapest observation that could change this is the KV shuffle itself: a level result is the strongest argument for the token stage, and a win postpones it.

**Second unmeasured alternative, a published task.** The 19:48 search covered only LongProc's 8K tier. The 2K tier was not gated; reference gates cost about 0.3 GPU-h a task on Slurm. I opened the [LongProc abstract](https://arxiv.org/abs/2501.05414): it says open-weight models "typically falter on 2K-token tasks", so a pass is not likely. I would buy it only after the shuffle.

#### Progress

**Six hours (15:45 to 21:45).** The first 2.5 hours were the most productive of the three days; the last three were idle.

- **Step 266 (belief tracking) dropped by its gate.** The uncompressed model is right on 33.4 % of steps (r3556).
- **Step 268 (interleaved counters) passed its gate.** The reference makes 2.80 recall slips a 100 lines (r3567). Three findings followed:
  - KV at 2 bit loses the model's own old output, more with distance: +7.8 [6.1, 9.8] a 100 beyond 32 lines.
  - An 8-bit state loses nothing.
  - The forgetting recipe costs 21.2 points and ends less often (52 against 97 %, r3572).
- **Steps 269, 269b, 269c: the first allocation gain on content.**
  - X beats all four PM-KVQ forms at .50 and .60: +11.1 [8.7, 13.4] and +7.7 [5.1, 10.6] against the best.
  - It makes fewer new recall errors against all four.
  - With state heads shuffled it collapses: −25.9 and −36.8 at caps .639 and .55 (r3581, r3582).
- **Step 270 (LongProc countdown 8K) dropped.** Reference accuracy is 33 % (r3583).
- **Step 271 (need weight) set aside in an hour.** It moves the state share by 0.35 points (p131). The price code is now 4.7 times faster (r3608).
- **18:46 on:** all gs14 cards free, waiting on the user (log 19:48, 20:46).

**What the last chosen direction established.** D1's test ran and came out positive, the first in three days: X − N on content, with missing lines equal and no gain by ending (log 16:51).
- **Left open:** one self-made task, one model, one sample a text.
- **Never tested:** D2's equal-byte state against KV exchange, which was chosen at 15:50.

**Three days.** The instrument was the root cause (right = ended). Within 90 minutes of a content instrument, five questions closed.

**Root cause of the present stall.** The problem as posed at head level has become too small. The band where order can matter lies between .60, where X loses nothing, and .50, where the floor fixes reach. The project still looked for a better order of state heads inside that band. The quantities that set the band, KV bytes and the 2-bit KV's far reads, stayed unexamined.

#### Lost time, with cause

- **The exchange test chosen at 15:50 was never run; a new score was built first.** The choice said "no new score before an exchange that wins is seen", yet step 271 followed at 17:13 and cost about 4 GPU-h (log 17:47).
  - As run, 271b also carried squared weights, a different score from the one intended (p130).
  - Cause: the decision's `test` field held only D1's test, and `plan.md` got no row for D2's.
  - Change: each chosen piece gets its own row in `plan.md`.
- **Three idle hours on eight cards (18:46 to 21:45).** An empty card is no fault, but the cause is fixable: both next steps were gated on the user, and no ungated control was sought. Change: when a step waits for the user, the plan names the best ungated control at the current level.
- **Arms sent before the reference gate (step 266, and 267 sent at once).** About ten runs went on a task dropped 16 minutes later (r3557 to r3566). This was corrected at step 268; nothing more is needed.
- **Caps .55 and .639 were re-run at the settled caps** (r3575 to r3582, then 269b). The user caught it; `mk` files should take caps only from the settled list.

#### Uncertainties

- The byte table is my arithmetic from constants in `sched179.py` and two log lines; I did not run the ledger.
- I searched only the log since 15:43 and `plan.md` for a KV shuffle; an older one may exist.
- The counters are the project's own task, so the outcome of the shuffle may not transfer.
- I did not verify that every LongProc task has a 2K tier; `p3_tasks.md` lists it for three.
- I ran no code and wrote nothing.


## The researcher's choice
{"review": "process/review/1229-2145", "time": "2026-12-29 21:55", "chosen": "D1 D2 D3", "why": "All three are ungated controls at the user's present level (layer / head), about 2.2 GPU-h together. D1 and D2 ask one question (state cut earlier or KV cut earlier than X at equal cap, reach, codec), done as the KV price x .25, 4, 8 in the same solver; x 2 left out (moves mean KV width by .02 to .04 bit). D3 asks whether X's choice of KV heads carries content at all: state heads were shuffled, KV never. All three are right that the wait since 18:46 was avoidable. Caution from the CPU: x .25 to x 8 moves the mean KV width at .50 by about .1 bit only, the state by 1 bit and more, so a small effect is expected. Token positions stay the user's choice.", "test": "step 273: Xa, Xd, Xe, XsH at .50 and XsK at .60 on the 100 counter texts against X on file; new recall errors on matched accesses, M = 1.0 a 100, rules frozen in mk273.py"}
