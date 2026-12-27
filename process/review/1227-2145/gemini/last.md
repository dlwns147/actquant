# Research review 1227-1545 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-27 15:00.
Reviewers: codex, claude, gemini.
Track kv is worked on by a session of its own beside the lead's: KV cache precision under fixed memory as the output grows; E-0572 / E-0573 of qtopics continue here (E-0195, E-0196, E-0197, E-0198)

Choose on the wake that shows it: `python3 scripts/lab.py choose 1227-1545 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>" --blocker B1="<how it is resolved>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## B1 (blocker: the running step may be invalid)
- claim: Step 157a's registered gate cannot establish that the score gets the isolated state timing decision right, or that additive unit prices work.
- evidence: E-0194/plan.md:1418-1421 tests JS/JK and seven-arm Spearman only. Swapping JI and JK alone still permits Spearman 0.964 and a passing JS/JK ratio. E-0194/log.md r1944 isolates JK-JI at +4.0 points.
- fix: Preserve the frozen reading, add the paired JK-JI damage sign and separate JI-JS contrast before promoting the score, and reserve the additivity conclusion for held-out unit exchanges.

## D1 (direction)
- next: Continue Step 157 with controlled state-versus-KV exchange tests before building the timed optimizer. Finish Step 156 alongside it.
- why: The automatic joint recipe works, but its KV order is hand-set. The contribution depends on whether measured future damage changes a real equal-byte decision beyond a fixed ranking.
- evidence: E-0194 r1944 JK-JI +4.0 [1.0,7.0], JI-JS +0.5 [-2.8,3.8], r2072 JKA-KAr +6.8 [3.0,10.8], r1941 JC-JK +1.8 [-1.5,5.0], r2030 JL-JK +1.0 [-1.8,3.8], read103.txt split-half signed exchange accuracy 84%, r1679 corrected per-text gain 0.3%.
- test: Read JK versus JI and JI versus JS separately in 157a, verify conversion positions, then compare additive fork prices against a fixed ranking on withheld equal-byte exchanges across horizons. Generate only where the schedules disagree.; cost: Existing 3 GPU-h replay, negligible extra analysis, then at most 6 GPU-h for forks. Reserve 25 GPU-h for conditional accuracy.
- decide: If the controlled timing sign holds and withheld exchanges achieve at least 70% correct with measurable improvement over fixed ranking, test the searched schedule against JKA at matched measured peak for +3 points with paired interval above zero. Otherwise retain the fixed ranking or change the damage target if both proxies miss the controlled sign.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Continue Step 157, but make the decisive test whether the score correctly prices an exchange between state and KV precision.** Then use that score to find a memory budget where lowering selected state heads beats the current fixed order. Finish the running fresh-item comparison alongside it. Defer the 9B accuracy campaign.

The most promising idea is that **the relative cost of losing a byte of state or KV depends on how long that loss will persist**. State errors accumulate through subsequent writes. A KV conversion incurs an immediate rounding error whose consequences depend on future reads. The evidence now warrants testing whether those different time profiles change the optimal allocation.

The user's 15:40 clarification makes this the central research question. JKA already delivers a substantial accuracy gain, but its KV rule remains oldest-first and the order of its conversions is hand-set (`experiments/E-0194/log.md`, 15:40). Another demonstration that JKA works would leave the principal contribution unresolved.

#### What changed in six hours

The previous review's main experiments succeeded in separating several explanations.

| Comparison | Result in percentage points | What it established |
|---|---:|---|
| JK − JI, identical KV widths | +4.0 [1.0, 7.0] | Keeping the precise state longer helps. |
| JI − JS | +0.5 [−2.8, 3.8] | Little evidence that KV history explains that gain. |
| JKA − KA | +8.8 [4.2, 13.2] | The automatic recipe retains a substantial advantage. |
| JKA − corrected KAr | +6.8 [3.0, 10.8] | Correcting the fixed state's writes leaves a meaningful advantage. |
| Never lower state, JC − JK | +1.8 [−1.5, 5.0] | Insufficient grounds for a finer timing search at this cap. |
| Lower all KV first, JL − JK | +1.0 [−1.8, 3.8] | The later feasible switch also failed to establish an improvement. |

All are N8 development comparisons, two seeds, from E-0194 `log.md`, r1944, r2015, r2072, r1941 and r2030. The preceding review's threshold for pursuing the ceiling result was +3 with the interval above zero (`decisions.jsonl`, 09:54). That threshold was missed. JC is useful evidence of limited room, although its point estimate is not a mathematical upper bound.

Three further advances matter.

- **Generalization.** JK beat progressive KV alone on fresh F4, F8 and F16 by 4.8, 3.8 and 10.5 points respectively (r1907, r2014, r2027). On F16, 92% versus 80% finished, while among the 146 jointly finished attempts the correct counts were 139 versus 138. This is predominantly a delivery-time advantage. Fresh long maths remains unestablished.
- **Controls.** The assembled published-component rival KD scored 59.2 against JK's 88.0, well below even K's 78.2 (r2076). KAr is the more informative rival. Its unused-text write check nevertheless missed the registered limit, .0339 versus .03, concentrated in head (12,20) (r2082). The accuracy comparison stands. Exclusive attribution to precision remains open.
- **Memory.** The repaired implementation reached identical measured N8 peaks of 77,612,896 held bytes and 39.1 MB maximum working memory in JK and K (r2028–29). This is one text per arm. N16 and the eventual searched schedule still need measured verification. The accuracy driver retained a decoded KV copy.

The KV track's corrected comparisons also support shifting effort to joint allocation. Progressive K beats PM-KVQ by 6.2 points on N8, while retaining four-bit KV throughout buys just +1.0 [−3.5, 6.0] on the paired seed (`E-0198/log.md`, 15:24). The running Step 156 comparison, r2088–2103, remains worthwhile because it tests the automatic recipe against the corrected control on fresh long puzzles.

#### Why the score deserves another attempt

Over three days the project moved from selecting a static answer map, through separating deadline effects from forgetting, to changing precision during generation (`decisions.jsonl`, December 24 21:49 through December 26 03:48). The critical discovery was that an apparently good distortion score could recommend a damaging state plan.

On December 26, I7 achieved only .40 of HX1017's KL yet lost 12.3 points naturally against a control with comparable constants (r1281). The forced-text comparison found better average thinking loss alongside worse closing and answer-token behavior (r1265). On December 27, preserving HX1017's forgetting while raising precision recovered seven points on 410 hard items with spare memory (r1796). That makes reconsidering distortion **under a held law** reasonable. It does not establish that KL now predicts accuracy.

The strongest overlooked opportunity is already in the records. Step 103's signed score ordered 84% of exchange pairs correctly in its split-half test (`read103.txt`, lines 13–16). Step 141 subsequently showed that analytical retention substantially mispredicted damage growth, while choosing separately for each text gained only 0.3% in the corrected pooled result (r1679, 04:54). Together these suggest an offline schedule based on **measured delay-dependent costs**, with a fixed-order comparator.

The researcher explicitly recognized at 15:40 that the earlier score had not been revisited after Step 142 changed the explanation. The underlying delay was in how conclusions were recorded. A failed accuracy test retired a score along with the uncontrolled assumption under which it failed. Record the assumption beside each rejected score and reopen its comparison when that assumption changes. This would have brought Step 103 back into consideration as soon as the held-law result arrived.

#### The cheapest decisive experiment

There is a specific weakness in the frozen Step 157a gate (`E-0194/plan.md`, lines 1418–1421).

It can pass while getting the cleanest known timing decision wrong. Reversing only JI and JK in an otherwise perfect seven-arm ranking yields Spearman **0.964**. The JS/JK ratio can still pass. Yet JK versus JI is precisely the comparison that isolated the value of retaining the state longer.

Keep the registered reading and add the following before spending the six GPU-hours on unit prices.

1. **Read the two controlled contrasts from the same replay.** Require lower predicted damage for JK than JI, with a paired interval above zero for damage removed. Report JI versus JS separately. A score attributing the improvement predominantly to the latter deserves no timing credit. Check both KL and the already planned sure-token loss.
2. **Verify the conversion positions.** The state premium is a fixed 7.6 MB, while the proposed replay shortens the horizon from 12,288 to 8,192. The ledger charges 598,016 and 851,968 bytes per two- and three-bit block (`code/joint144.py`, lines 33–46). Merely changing the terminal horizon does not preserve relative switch positions. Print the actual positions and delay windows alongside N8's 5,445 and 7,365 medians. If necessary replay the original positions on longer available texts.
3. **Test additivity on withheld exchanges.** Fork from identical stored codes. Compare lowering a selected head group against freeing the same bytes from KV blocks, including the second KV cut conditional on the first. Fit on half the calibration texts and compare summed prices with whole-schedule damage on the other half. Require at least 70% correct exchange signs and a measurable advantage over a single fixed ranking. If delay-independent prices do equally well, retain the simpler offline ranking.
4. **Buy accuracy only where the schedules disagree.** Use unlabeled lengths to choose a tighter feasible cap or a longer regime where both cuts are available with substantial generation remaining. Freeze the predicted winner against JKA and an independently ranked static allocation. Require +3 points over JKA with a paired interval above zero at matched measured peak. Reserve unseen items for that claim.

The initial contrast costs essentially nothing beyond the existing three GPU-hour replay. The remaining budgets are six GPU-hours for forks and 25 for accuracy (`plan.md`, line 1421). The purpose of the next six hours is to earn that last expenditure.

#### Strongest alternative

The strongest alternative is **a simple fixed ranking of state heads and KV blocks**, with no horizon-dependent optimization. The [joint quantization study](https://arxiv.org/abs/2611.38968) reports weak interaction between the memories, and [PM-KVQ](https://arxiv.org/abs/2505.18610) already supplies progressive KV allocation. Together with Step 141's weak benefit from text-specific choice, this is a serious rival. The cheapest observation that could favor the more ambitious method is a reproducible reversal of an equal-byte exchange across remaining horizons that survives comparison with the best fixed ranking.

I would set aside the planted-recall alternative proposed in `process/consults/c129/answer.md`. Step 137 found that the state alone retained only 3.4–3.9% of the listed facts (`plan.md`, line 1416). That target risks systematically underpricing the component responsible for the observed reasoning gain. If both output-damage measures fail, the better next target is the probability of completing a correct answer by the deadline, starting with Step 114's stored closing and answer-token measurements.

There is no evidence that GPU scarcity was the principal constraint this window. The eight cancelled Step 149 submissions consumed only 66 GPU-seconds in total (`runs/r1946`–`r1953/slurm.json`). The earlier 13–14 GPU-hours of cross-card repeats identified by the KV track now have a submission guard (`E-0198/log.md`, 09:55). The material opportunity is faster reuse of discriminating evidence.

## D2 (direction)
- next: Run Step 157a (held-law whole-schedule replay on 32 own texts) immediately with state-only vs KV-vs-state ranking and </think> log-prob shift logged beside KL and sure-token loss; if it passes, build Step 157b with per-head-group staged state lowering interleaved with KV 4->3->2 under a time-indexed ILP and test it against fixed-order JKA in a binding tight-cap regime where JKA converts early (~3K-5K on N8 or tighter cap on N16/F16). Let running Step 156 (r2088-r2103) and Step 155 9B gate/law jobs (r2085, r2087) finish, but hold new 9B accuracy arms until Step 157 settles the score and search.
- why: Steps 146p-153 already established equal-peak, fresh-item, and automatic-recipe wins for the fixed hand-set order JK/JKA on 4B, while the user explicitly directed at 15:40 that the KV score, state score, common unit, and joint search are the required contribution and take priority over replication. On N8's current cap, whole-state timing is already at the ceiling (JC 89.8 vs JKA 89.8, JL - JK +1.0), so a searched schedule must use per-head staged state lowering and be tested where JKA is forced to convert early.
- evidence: process/goal_sources.md (12-27 15:40), E-0194/plan.md (Steps 148-157), read148b.txt (JK - JI +4.0 [1.0, 7.0]), read150.txt (JC - JK +1.8 [-1.5, 5.0]), read152.txt (JL - JK +1.0 [-1.8, 3.8]), read153_kr.txt & regrade153b.txt (JKA - KAr +6.8 / +5.8 by value), read151c.txt (F16 JK - K +10.5 [3.5, 18.0]), E-0194/prior/k45/answer.md, process/consults/c129/answer.md
- test: First, Step 157a kill test on 32 fixed texts over 7 N8 schedules (KL(JS)/KL(JK) 95% CI > 1 and Spearman >= 0.7, with state-only vs KV-vs-state exchange and </think> shift reported). If PASS, Step 157b per-unit held-law forks + time-indexed ILP (staged per-head state + KV blocks) vs fixed-order JKA on a tight-cap N8/N16 panel where JKA converts early (200 items, 2 seeds, L40S, equal cap, natural, value-graded).; cost: Step 157a: ~3 GPU-h; Step 157b forks + ILP: ~6 GPU-h; tight-cap accuracy test vs JKA: ~6-9 GPU-h (15-18 GPU-h total).
- decide: If 157a passes (KL or sure-token loss ranks both state timing and KV-vs-state exchange), build 157b with per-head staged state cuts and test JKS - JKA on a tight cap (carry JKS to 9B if JKS - JKA 95% CI > 0 and >= +3; if JKS matches JKA within ~2 points even under tight caps, report that the score explains/derives the fixed order and resume 9B transfer); if 157a fails on KL and sure-token loss (especially if KV-vs-state exchange inverts), drop additive KL and check whether </think> shift or a different exchange weight explains the inversion before launching 157b.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Make `Step 157` (a unified, held-law KV + state score and timed ILP search) the sole priority for the next six hours, while letting the already-running `Step 156` (`r2088–r2103`) and `Step 155` 9B gate/law jobs (`r2085`, `r2087`) finish without launching new 9B accuracy arms.**

Add two targeted adjustments to `Step 157` before launching `157a` and `157b`:
1. **Decompose `157a`’s replay output (0 extra GPU-h):** On the same 32 fixed texts and 7 schedules (`S, K, JS, JI, JK, JL, JC`), separate **state-timing ranking** (`K, JI, JK, JC`, identical KV history) from **KV-vs-state exchange ranking** (`JS, JK, JL`, trading KV bits for state bits), and log `</think>` log-probability shift beside `KL(R || schedule)` and sure-token loss. That immediately reveals whether uniform token KL gets the KV-to-state exchange rate right or only ranks state-only timing.
2. **Search per-head (or head-group) staged state lowering interleaved with KV 4→3→2 in `157b`, and test it in a cap regime where fixed-order `JKA` converts early (~3K–5K on N8, or a tighter cap on N16/F16).** Searching only the *whole-state* switch time cannot beat `JKA` by a meaningful margin on N8: `JKA` already scores `89.8` (`91.5` by value), equal to the over-cap ceiling `JC` (`89.8`), and delaying the whole-state switch to 10.7K (`JL`) added only `+1.0 [-1.8, 3.8]` ([read150.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read150.txt), [read152.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read152.txt)). By contrast, lowering the ~500+ low-damage state heads early while keeping the ~100–200 high-damage heads at 8-bit through the KV 3→2 phase is the one concrete mechanism that can beat `JKA`’s fixed whole-state order where memory binds earlier (where `JS`/`JI` lost `-4.0` to `-4.5` points).

#### Comparison with the current course and strongest alternative
- **vs. Continuing the pre-15:40 course (9B transfer arms first, deferring the joint score/search):** The user explicitly rejected that order at 15:40 ([goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md)): lowering KV and state together in a hand-set order (`JK`/`JKA`) is not the contribution—the KV score, the state score, how they share one unit, and how they are searched come first. Even a clean 9B win for `JKA` would still lack a KV score and a joint search.
- **vs. Strongest unmeasured alternative (a non-KL target: planted-value recall as in Codex [c129/answer.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/consults/c129/answer.md), or a direct closing-hazard score):**
  - *Planted-value recall* is already contraindicated by `Step 137` ([RESEARCH.md](file:///login2-data/leesangjun/SJ/actquant/rloop/RESEARCH.md)), which measured that listed facts are recalled almost entirely from KV (state alone carries 3.4–3.9%), so a recall-only price would underprice state heads against Steps 142, 144, 148, and 153.
  - *Closing-hazard / `</think>` log-odds shift* is the strongest live alternative if `KL` fails `157a`, because every accuracy gain from 12-24 to 12-27 comes from earlier completion while both-ended texts stay level (`324/318` in `Step 153`, `139/138` in `Step 151 F16`). However, the user warned on 12-26 (01:41, 02:44) against making output length/termination a heuristic objective.
  - **Cheapest observation that could change this choice (0 extra GPU-h inside `157a`):** Log sure-token probability loss (already in `157a`) and `</think>` log-prob shift on the same 32 `157a` replay texts. If `KL` fails (`KL(JS)/KL(JK) <= 1` or Spearman `< 0.4`) while sure-token loss passes, promote sure-token loss to `157b`; if both fail while `</think>` shift passes, surface that trade-off to the user before adopting a closing-based price.

---

#### Progress

#### Last six hours (12-27 09:45 → 15:45)
The `1227-0945` chosen direction (`D1 D2 D3`) was executed thoroughly and retired every major empirical doubt about `JK`/`JKA` on Qwen3.5-4B:
- **True continuous peak memory verified (`Step 146p`, `r1984`, `r2016`, `r2028`, `r2029`):** After fixing two harness/conversion leaks (old 24-layer codes held for one step + a `packed98` closure), torch-allocated bytes equaled the ledger at every step at **N4 and N8 real caps** (one text each), with identical `41.7 MB` outside the ledger and `39.1 MB` peak step working memory in both `JK` and `K` (conversion `36.5 MB`; [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L3225-L3310)).
- **Fresh-item confirmation across all three length classes (`Steps 147, 151`):** `F4` (200 items, 2 seeds): `JK 95.0` vs `K 90.2`, `+4.8 [1.0, 8.5]` at 97.5% (by value `+4.5 [1.2, 7.8]`); `F8` (120 items, 2 seeds): `98.8` vs `95.0`, `+3.8 [0.8, 7.1]` (ceiling-compressed); `F16` (100 fresh puzzles, 2 seeds): `86.5` vs `76.0`, `+10.5 [3.5, 18.0]` ([read151c.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read151c.txt)). `N16` two-seed (`Step 144`): `JK 86.2` vs `K 72.0`, `+14.2 [9.2, 19.5]` (by value `89.0` vs `74.5`, `+14.5 [9.5, 19.5]`; early lead repeated in seed 2 at `+18.0 [10.5, 25.5]`).
- **Timing, ceiling, and time-model tests on N8 (`Steps 148, 150a, 152`):**
  - `D2`’s one-factor time model failed on its own N8 panel (`+4.7` predicted vs `+9.8` actual) and on N16 (`+1.3` vs `+19.5` seed 1); dropped cleanly at 09:54 ([plan.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/plan.md#L1333)).
  - `Step 148` (`JI`): holding 8-bit state longer at identical KV widths earned `+4.0 [1.0, 7.0]` (`JK 88.0` vs `JI 84.0`; `JI - JS = +0.5 [-2.8, 3.8]`, [read148b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read148b.txt)).
  - `Step 150a` (`JC`, +7.6 MB over cap) scored `89.8` (`JC - JK = +1.8 [-1.5, 5.0]`, [read150.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read150.txt)); `Step 152` (`JL`, all KV to 2-bit before state) scored `89.0` (`+1.0 [-1.8, 3.8]`, [read152.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read152.txt)).
- **Automatic recipe, corrected fixed-state control, and published-parts rival (`Steps 149, 153, 150`):**
  - `JKA` (no `HX1017`: `A2` widths + `F1` forgetting) scored `89.8` vs `K 78.2` (`+11.5 [7.2, 15.8]`), `KA 81.0` (`+8.8 [4.2, 13.2]`), and write-corrected `KAr 83.0` (`+6.8 [3.0, 10.8]`; by value `91.5` vs `85.8`, `+5.8 [2.2, 9.5]`; early lead `+13.8 [9.8, 18.2]`, [read153_kr.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read153_kr.txt), [regrade153b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/regrade153b.txt)). On 16 unused texts (`r2082`, [law153u.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/law153u.txt)), `KAr` missed the `.03` mean absolute `b` limit (`.0339`, driven by outlier head `(12,20)` at `+1.423`; without it `.0264`), so `KAr` stands as the corrected fixed rival without claiming exact write-matched mechanism.
  - `KD` (`Step 150`, DB7 + decay constants + doubled decay + K’s KV) scored `59.2` (`JK - KD = +28.7`, `19.0` below `K`, [read153_kd.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read153_kd.txt)).
- **Track kv (`E-0198`):** Closed after delivering N16 seed 2 `K` (`74.0`, mean `72.0`) and confirming by value-regrading that all KV verdicts stand (`K - PM-KVQ` N8 `+6.2 [1.2, 11.2]`; `C - H` pooled paired `+1.2 [-2.2, 4.8]`, [E-0198/log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0198/log.md#L244-L251)).
- **In flight at 15:45:** `Step 156` (`JKA` vs `KAr` on fresh `F16`, `r2088–r2103`), `Step 155` Qwen3.5-9B amended exact gate (`r2087`) and 4/3/2/6-bit laws (`r2085`), and `Step 157a` code build.

#### Three-day arc and root cause where it stalled
- **12-24/25:** Established that `HX1017`’s lead is mostly head-specific forgetting speeding completion.
- **12-26 → 12-27 03:45:** Nine joint nulls because higher state widths silently altered forgetting; meanwhile the unified KL price (`Step 103`) was dropped after `Step 114` (`I7 -12.3`) without re-testing it under a held forgetting law.
- **12-27 03:45 → 15:45:** Decoupling bits from forgetting unlocked large, reproducible equal-peak joint wins (`+4.8` to `+14.5`).
- **Root cause of the current gap against the user’s goal:** **The project validated a hand-set fixed order (`JK`/`JKA`) instead of returning to the unified KV + state score and search once `Step 142` removed the forgetting confound.** Because `JC - JK = +1.8` on N8 looked near ceiling, both the researcher and the 09:45 review deferred scoring/search in favor of replication (`F8`, `F16`, `KAr`, `KD`, `9B`), leaving `JKA` with no KV score, no common KV/state unit, and no search over lowering times or head-level schedules. **Goal status: NOT MET** until a unified score + search is built and shown to earn its place (and then verified on 9B).

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

- **Minor GPU waste from pre-launch spec/gate slips (~0.38 GPU-h total, plus 12.5 CPU-h login-node spin):** `r1906` (`0.01 h`, `{gpu}` template bug, fixed in kit), `r1926` (`0.17 h`, `146n` crash on finished row), `r1946–r1953` (`0.02 h`, `JKA` launched at risk before law check passed), `r2078/r2079` (`0.14 h`, duplicate-schedule spec bug + failed cancel), `r2084/r2086` (`0.03 h`, 9B exact gate limit `0.1` below BF16 grid `0.125`, then `topk(2)` vs `argmax` tie-break caught by [p82.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p82.md)), and `E-0198 mk198x.py` spinning 12.5 h on the login node.
  - *Why it could happen:* Launchers and gate scripts lacked a shared CPU preflight asserting per-row schedule distinctness, `argmax` parity, and per-head max-residual bounds (such as `(12,20)` in `law153u.txt`).
  - *One change that ends it:* Add a 10-second CPU preflight check to the driver template that verifies schedule uniqueness, `argmax` selector parity, and per-head max residual before submitting GPU runs.
- **Late grader/scorer bugs (0 GPU-h lost, CPU re-scoring only):** `score169.py` truncated N16 maths at `16,384` tokens (caught 10:01) and graded maths by exact string match (caught 15:23; [regrade153b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/regrade153b.txt)). No frozen verdict changed.
  - *One change that ends it:* Make the value-aware grader reading `max_tokens` from the panel spec the single default grader for all panels.
- **No scientific record of consequence was missed** in this window; partner reviews (`p77–p82`), consults (`c128–c129`), and prior check (`k45`) were read and applied promptly.

---

#### Material Uncertainties

- **Whether KL prices the KV-vs-state exchange rate:** `157a` may rank state-only timing (`K < JI < JK < JC`) while misranking `JL` or `JS` against `JK` if 2-bit KV noise inflates token-average KL without delaying completion.
- **Headroom for a searched schedule over fixed-order `JKA`:** Track kv showed `C - H` is only `+1.2 [-2.2, 4.8]` (pooled paired) and `Step 152` showed `JL - JK = +1.0 [-1.8, 3.8]` at N8’s cap. Whether per-head staged state lowering + KV-block scheduling can clear `+3` points over `JKA` at a tighter cap or longer length is unmeasured (and `2612.27765` in [k45/answer.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/prior/k45/answer.md) warns that horizon weighting can leave discrete allocations unchanged).
- **Scale-down shift in `157a`:** Running N8’s cap rule at `8,192` instead of `12,288` shifts the fixed `7.6 MB` state delta ~6–8 percentage points earlier in relative length; all 7 schedules stay strictly ordered, so it is a minor calibration shift rather than a blocker.
- **Fresh maths at N8/N16 and second model (`Qwen3.5-9B`):** Fresh-item gains at `F4/F8/F16` are established on puzzles only (maths at `F4/F8` is small/open; `F16` has 0 maths), and 9B has not yet passed its exact gate.
- **Scope read:** `PROMPT.md`, `root.txt`, `event.md`, `last.md`, `prompts/gap.md`, `process/goal_sources.md`, `RESEARCH.md`, `E-0194/plan.md` (lines 1310–1421), `E-0194/log.md` (lines 3060–3392), `E-0198/log.md` (lines 200–251), `E-0194/partner/p82.md`, `E-0194/prior/k45/answer.md`, `process/consults/c129/answer.md`, `E-0194/read148b.txt`, `read150.txt`, `read151c.txt`, `read152.txt`, `read153_kr.txt`, `read153_kd.txt`, `law153u.txt`, `regrade153b.txt`, and targeted `jobs.jsonl` lines. Ran no project code, wrote nothing, opened no other review folder.

## D3 (direction)
- next: Continue Step 157, amended: (1) before any 157a output add the bytes-only rival and read the verdict on the equal-memory pairs with accuracy on file (JS/JK, JL/JK, JR/JK, JI/JS, read-weighted vs oldest-first), plus a frozen closing-log-odds column from step 114(b); (2) in 157b compare the sum of unit fork damages with 157a's whole-schedule damage on the same texts, and include forks of prompt KV blocks vs state heads lowered at the first generated token; (3) take the search's schedule to the 9B as a frozen prediction against the fixed order and KV only, rather than seeking +3 over JKA on the 4B's present caps. Step 156 and the 9B gate and laws go on.
- why: The user asked for the score and search (03:45, 03:52, 15:40). At present caps the hand order already equals the over-cap ceiling, so a win needs a regime where the choice is real; and 157a as frozen passes its rank clause without any price, leaving one sign at a 55 % forecast to licence 31 GPU-h.
- evidence: plan.md 1413, 1418-1419, 774, 787, 869, 1394, 1402; read103.txt 14-15 (exchange pairs G 70 %, I 77 %); log.md 15:40 (S 92 %, price never drove an arm); r2015 JKA 89.8 = JC 89.8 (r1941); step 152 JL - JK +1.0 [-1.8, 3.8]; state lowered at 5.4K / 7.4K / 10.7K / never = 84.0 / 88.0 / 89.0 / 89.8; r2072 early lead +13.8 [9.8, 18.2]; 153 of 400 JKA texts convert on N8; my count: bytes-only Spearman about .89 over the seven schedules
- test: 157a on the 32 own texts with three frozen columns (KL, sure-token loss, closing log-odds) against the bytes-only rival on the equal-memory pairs; beside it, per-byte fork damage of prompt KV 4 to 3 against state 8 to 4.4 at the first generated token; cost: 157a 3 GPU-h as budgeted (columns and rival add none); the token-0 forks sit inside 157b's 6 GPU-h; the additivity check is free; 9B arms as already budgeted in step 155
- decide: if a column beats bytes-only on the equal-memory pairs and gets JS/JK right then build 157b's tables with that column as the unit (S's quadratic form if the sum misses whole-schedule damage) and freeze the 9B schedule from them; if the token-0 forks put prompt KV within about two times the state per byte, or reversed, then spend the accuracy budget on a long-prompt panel as kill test 2; otherwise (no column beats bytes-only) tell the user that output damage on forced texts does not price lowering times, keep JKA's order as measured, and carry the 9B with the fixed order

### D3: the reviewer's whole analysis (read it all before choosing)

Evidence is in; here is the review.

#### Research review 1227-1545

#### Recommendation

**Continue Step 157 (the score and the search), as the user ordered at 15:40, but change what its first test must show and where its win is looked for.** Step 156 and the 9B gate and laws keep running beside it.

Three changes, in this order:

1. **Amend kill test 157a before any output so that a pass means something.** As frozen (`plan.md` 1418–1419), a pass needs Spearman of at least .7 over seven schedules and KL(JS)/KL(JK) above 1.
   - Four of the seven schedules are ordered by bits alone: S and K have less than every joint arm, JI is JK with the state lowered sooner and the freed memory left unused, and JC is over the cap.
   - By my own count, a score that only integrates bytes in use ranks them S < K < JI < {JS ≈ JK ≈ JL} < JC, which gives Spearman of about .89 against accuracy. So the Spearman clause passes with no price at all.
   - The whole test then rests on one sign, JS against JK, which the researcher forecasts at 55 %.
   - Step 103 had the right rule and it was not carried over: "Trivial rival: bytes freed alone must be beaten" (`plan.md` 774).
   - The fix costs no extra GPU. Add the bytes-only rival and read the verdict on the equal-memory pairs with accuracy on file: JS/JK +4.5, JL/JK +1.0 open, JR/JK −1.5, JI/JS +0.5, and track kv's read-weighted against oldest-first −0.5.
   - The score should also reproduce two magnitudes: the state going from 8 to 4.4 bit early costs a lot (+13.8 before any KV is lowered, r2072), and lowering old KV costs about 1 point (C − H).

2. **Add a second column in the unit the accuracy records actually move in.** Every joint gain on file is texts that finish in time; texts both arms end are equally right (r2072: 324/318 of 335; F16: 139/138 of 146).
   - Step 114(b) already built the readout on forced texts: summed log-odds of `</think>` at its own place and expected early closes (`plan.md` 869).
   - Freeze it as a column of 157a on the same replays. It is the bridge between "damage" and the observed mechanism, and A2F's law was itself derived from the closing chance.
   - This is not "does not end" used as a score, which the user ruled out on 12-26 02:44. It is the model's own closing probability under a perturbation, a measured quantity that can sit inside the survival-weighted sum (S(s) then depends on the schedule).
   - Say this plainly to the user rather than adopting it silently.

3. **Test additivity explicitly in 157b, and choose the regime for the win before spending the 25 GPU-h.** These are two separate gaps, covered in the next two sections.

#### Additivity is the open question, and 157a does not test it

157a replays whole schedules, so it tests the target (KL), not whether unit prices add. The integer program in 157b minimises a sum of unit costs.

The strongest record against a plain sum is step 103. The additive prices G and I ordered KV-for-state exchange pairs 70 % and 77 % right (`read103.txt` 14–15). The signed-sum-squared price S reached 92 % (`log.md` 15:40). Step 103c found the first-order sum saw a fifth of a wide state's damage (`plan.md` 787).

The researcher has already made step 103's price the default for 157, which is right. The missing check is free once both parts exist: the sum of unit fork damages against the whole-schedule replay damage of 157a on the same 32 texts. If the sum misses, the program needs S's form (a quadratic objective), not a linear assignment.

#### Where a win can exist

The researcher's own ROOM paragraph is correct (`plan.md` 1413): on N8, JKA 89.8 equals the over-cap ceiling JC 89.8, and JL added +1.0 [−1.8, 3.8]. Three more facts make the room small by construction:

- **Most texts never reach a decision.** Only 153 of 400 JKA texts convert on N8 (`plan.md` 1394), and on F16 the conversion comes at about 15,800 tokens (`plan.md` 1402).
- **The cap cannot be tightened.** It is the floor plan at the limit (2-bit KV, 4.4-bit state), and step 142 showed the state frees at most 0.74 MB below 4.4 bit.
- **Lowering head by head buys little.** By my arithmetic, 7.6 MB is about 1,100 tokens of 3-bit KV, so staged lowering delays the average head by about 550 tokens. The measured dose–response (state lowered at 5.4K / 7.4K / 10.7K / never: 84.0 / 88.0 / 89.0 / 89.8, `log.md` 12:53) puts that at well under 1 point.

So no schedule from any score will show +3 over JKA at the present caps and prompt lengths on the 4B. Building 157b's accuracy arms there would buy an explanation, not a win. Two places can hold a win:

- **The 9B, as a prediction.** No hand-set order exists there. Let the search produce the 9B's schedule from its own forks and survival curve, frozen before any 9B accuracy. Run it against the fixed order (JKA-kind) and KV only. This turns the second model from replication into the test of the method, and it answers the user's "this comes before replication". The 9B arms then wait only for 157b's tables, not for a 4B win.
- **Memory that binds from the first generated token.** See the next section.

#### Strongest unmeasured alternative: early binding

The largest effect in the whole record is early state precision: +13.8 to +20.5 before anything is lowered (r2072; N16 `log.md` 11:43). At present it is never a decision, because 8-bit state plus 4-bit KV always fits at the start with prompts of at most 1,323 tokens.

With a long prompt it becomes one. By my ledger arithmetic, once the prompt exceeds roughly the generation limit minus 1,600 tokens, the 8-bit state and a 4-bit prompt cache cannot both fit at token 0. The choice "prompt KV to 3 bit, or state to 4.4 bit" is then real from the start. Step 137 says listed facts are recalled from the KV cache, so demoting prompt blocks should cost more than demoting old reasoning. That is exactly where a fixed "KV first" order could be wrong and a score could differ.

**Cheapest observation:** no new panel. In 157b's fork set, include one unit that is the oldest (prompt) KV blocks and one group of state heads, both lowered at the first generated token, on the longest-prompt calibration texts. That is a few forks inside the 6 GPU-h already budgeted.

- If the state costs several times the prompt KV per byte, the fixed order is right there too. Do not build a long-prompt panel.
- If they are within a factor of about two, or the order reverses, that is the regime for kill test 2 and for the accuracy budget.

I would not buy JC on N16 (about 13 GPU-h): the same forks answer the room question more cheaply.

#### Progress

**Six hours (09:45 to 15:45).** The last choice (D1 + D2 + D3) was carried out almost completely and it moved the goal.

| Step | Result | Meaning |
|---|---|---|
| 149 (r2015) | JKA 89.8, K 78.2: +11.5 [7.2, 15.8]; JKA − JK +1.8 [−1.8, 5.2] | The win does not need the hand-made plan |
| 153 (r2072) | JKA − KAr +6.8 [3.0, 10.8]; by value +5.8 [2.2, 9.5] | Joint use beats the corrected fixed state of the same law |
| 148 | JK − JI +4.0 [1.0, 7.0] | Only the state's lowering time differs: the one clean factor |
| 152 | JL − JK +1.0 [−1.8, 3.8] | Timing search on N8 ends |
| 150a (r1941) | JC − JK +1.8 [−1.5, 5.0] | JK is near the over-cap ceiling |
| 147 / 151 (r2014, 13:02) | Fresh items: F4 +4.8, F8 +3.8 [0.8, 7.1], F16 +10.5 [3.5, 18.0] | Sign holds on items never used; puzzles only at F16; fresh maths not shown |
| 144 N16 (r1925) | JK − K +14.2 [9.2, 19.5] | Development items |
| 146p (r2016, r2028, r2029) | Held bytes = ledger, never over the cap | One text each at N4 and N8; N16 not measured |
| 150 (r2076) | KD 59.2, 19 below KV only | A weak rival, correctly told as such |

Limits the researcher has already recorded honestly:
- The unused-text law check failed (r2082: mean absolute b .0339 against a limit of .03, one head), so no mechanism is claimed for step 153.
- The D2 time model failed on its own panel.
- 2611.38968's static cell does not fit these caps.
- The 9B's exact gate is being repeated (r2087).

**Three days.** 12-24: the ranking is who ends. 12-25: the forgetting law reproduces HX1017. 12-26: nine nulls for a joint arm. 12-27 morning: bits separated from forgetting, first joint win. 12-27 afternoon: the win made automatic, confirmed on fresh items and at measured memory.

On the user's acceptance test the 4B is close. What is owed: measured peak at N16, fresh maths, and a second model.

**What the last direction left open.** The score and search. All three reviewers at 09:45, mine included in effect, made the queue conditional on room at N8 or deferred it. The room was absent, so the method question was parked for six hours. The user had asked for it at 03:45 and 03:52 and again at 15:40.

#### Root cause

The gate for building the method was "accuracy room on the current panel". The current cap rule and short prompts make the hand order hit the ceiling, so the gate could never open.

The price already on file was not returned to. Step 103's S price was stopped by step 114, whose cause (forgetting moving with width) step 142 removed at 06:09. The researcher says so at `log.md` 15:40.

**The one change:** when a result removes the stated reason a line was stopped, the plan entry of that result lists the stopped lines it reopens. And the method is gated on predicting the equal-memory exchanges on file, not on room at one cap.

#### Work bought twice or lost

All small this window, with one shared cause: limits and specs frozen without a dry check against known scales.

- The 9B exact gate limit (0.1) was below the BF16 logit step of 0.125 (r2084, one run).
- Step 149's law limit sat at the reference's own noise (`plan.md` 1359). The JKA parts sent at risk were cancelled and resent (r1946–r1953, at most about 4.5 GPU-h, the actual figure not on file).
- r2078 ran with a wrong row schedule.
- Two grading faults were found late: the N16 maths cut at 16,384 tokens, and string-compared maths answers (15:23). No verdict changed, but every maths number moved.

**The one change:** before freezing a numeric limit, compute the same statistic for the reference against itself and write it beside the limit. The researcher did this by hand for the amended 9B gate.

Slurm L40S start estimates of 12-28/29 forced repeated moves to gs14; no GPU-hours are recorded as lost.

#### Uncertainties

- The Spearman of .89 for a bytes-only score and the 550-token staging estimate are my arithmetic from numbers on file, not measured.
- I did not open E-0198's log for this window, partner files p77–p82, or the per-item records.
- I made no new literature search; prior k45 (15:44) is the source for published neighbours and I did not reopen its papers.
- The long-prompt regime is untested on this model. It may be that prompt KV at 3 bit is as cheap as old reasoning KV, in which case the fixed order stands everywhere.


## The researcher's choice
{"review": "process/review/1227-1545", "time": "2026-12-27 15:52", "chosen": "D1 D2 D3", "why": "All three say: go on with step 157 (score and search), finish 156 and the 9B gate, no 9B accuracy yet. Taken: controlled timing contrast JI/JK, bytes-only rival, printed positions, closing log-odds as diagnosis (157a); withheld exchanges, sum against whole schedule, first-token fork (157b); 9B as a frozen forecast of the search. Not taken: closing odds as the score by itself.", "test": "157a: KL(JS)/KL(JK) and KL(JI)/KL(JK) both above 1 with 95 % intervals, Spearman >= .7, bytes-only beside it; then 157b: >= 70 % of withheld equal-byte exchanges right and better than one fixed ranking; then +3 over JKA where the schedules differ.", "blockers": {"B1": "plan.md amended 12-27 15:52 before any 157a output: JI/JK interval above 1 required beside the frozen rule, bytes-only rival, real positions printed; additivity left to withheld exchanges in 157b"}}
