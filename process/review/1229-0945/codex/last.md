# Research review 1229-0345 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-29 03:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1229-0345 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Finish step 240 while testing whether residence time reverses the preferred state width in heads that X actually lowers. Use non-repeated closed-loop replay and an equal-byte exchange of complete head trajectories.
- why: A duration-dependent width reversal could supply the missing dynamic-state contribution. The two spectacular examples are already protected by X, so transfer to exposed heads is the decisive question.
- evidence: E-0194 r3402-r3409, read239.txt: isolated 4/2-bit KL ratio 7.9 [7.0, 8.9]. E-0191/specs/q179{a,b,c}{50,60}X{0,1}.json: heads 16 and 17 never below 6 bits in 2400 schedules. N8 head 6 reaches 1024 writes at 4 bits in 341/400 at .50 and 263/400 at .60. r3394-r3401: fitted price +339% KL at 2 MB and -29% at 8 MB.
- test: Measure inherited error, fresh rounding, their signed cross-term and next-read damage over real width transitions. Freeze short and long predictions, then replay X against matched trajectory exchanges including heads 6 and 75 at N8 .60, a layer-only control and step 240. Keep KV timing and bytes identical.; cost: CPU screen in parallel with step 240, then approximately 1–2.5 GPU-hours for a small paired replay, based on 2.33 GPU-hours for step 239. Natural generation only after transfer.
- decide: If exposed heads show the predicted crossover and exchanges lower held-out cumulative KL beyond the layer control, derive a residence-time trajectory allocator and test natural N8 .60 and .50 accuracy against X and the strongest rivals. Otherwise retain step 240 under its frozen rule and drop the reversal as an allocation method.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Make the width reversal earn a place in the dynamic allocator

**Keep step 240 running, and use the next six hours to test whether the cost of a state width depends on how long a head will remain there.** The strongest discovery this window is that repeated 4-bit writes can eventually cause substantially more damage than 2-bit writes. The opportunity is a method that predicts when to skip an intermediate width or delay entering it, while paying for that decision elsewhere in the same memory budget.

There is an important qualification. I checked the actual X schedules. **The two heads exhibiting the spectacular reversal never enter 4 bits in X.** Across all 2,400 schedules at .50 and .60, layer-0 heads 16 and 17 finish at 6 and 8 bits respectively. Protecting them cannot improve X. The immediate question is whether the same phenomenon occurs in heads that X actually exposes.

There is a particularly cheap place to look. Layer-0 head 6 is scheduled to spend at least 2,944 tokens at 4 bits in every N8 .50 schedule and 4,352 at .60. Actual generation reaches at least 1,024 tokens into that interval in **341/400 and 263/400** cases respectively. At .60, global head 75 enters 6 bits and stays there. Exchanging their width trajectories gives a concrete equal-memory intervention with unchanged KV timing. Use these as a diagnostic pair, alongside other exposed heads selected by the same rule before seeing outcomes.

I obtained these counts directly from `E-0191/specs/q179{a,b,c}{50,60}X{0,1}.json` and `E-0194/b/results/side_q179b{50,60}X.json` in the experiment data store. The counts concern scheduled exposure and generated length. They establish opportunity, not sensitivity.

#### What changed in six hours

The previous review's chosen direction produced useful negative evidence and a much stronger question.

| Test | What it established | What remains open |
|---|---|---|
| 227, r3314–r3321 | Loss on digits and values separated harmful from harmless cuts by only 1.07× against the required 2×. All-token loss gave .87×. | The proposed binding-token account failed its first quantitative test. |
| 225, r3309–r3310 and companion runs | Lowering 98 third-quarter heads to 3 bits lost 36.5 puzzle points. Even 4 bits lost 24.5. Entropy forecast both harmful before grading. | The 4-bit entropy forecast was barely above threshold. The mechanism and a reliable price were unresolved. |
| 234–235, r3349–r3356, r3336–r3348, r3357–r3361, r3370–r3377 | None of six proposed scores passed the original joint criterion. On eight unseen sets, reverse KL ranked puzzle loss at .952, forward KL .905, entropy .762. Equal-byte 3-bit allocations achieved 81.9, 49.4 and 14.4% according to head selection. | Every score got that large equal-byte comparison right. No new score established an advantage over ordinary replay. |
| 236, r3378–r3401 | A fitted per-head price beat X by 29% in KL at 8 MB freed and 23% at the .50 endpoint. It also beat the layer-only price by 62% at 8 MB. At 2, 4 and 6 MB it was worse than X by 339%, 297% and 68%. | Head selection matters. Fitting on heavily damaged random plans failed to resolve cheap decisions early in the schedule. |
| 239, r3402–r3409 | On 40 paired texts, the two isolated heads at 6/4/3/2 bits incurred 9.8/419/138/53 nats. The 4-to-2 ratio was 7.9 [7.0, 8.9]. Keeping layer 0 at 6 while the rest ran at 4 reduced KL from 852 to 129. | The reversal is real for the tested intervention. Its prevalence, cause and value under actual memory pressure remain unmeasured. |

Sources throughout are `experiments/E-0194/log.md`, 12-28 22:34–12-29 03:45, `read227.txt`, `read234.txt`, `forecast235.txt`, `grade235.txt`, `read236b.txt`, and `read239.txt`.

The strongest benchmark improvement came from a separate intervention. XW put 162 heads at 2 bits immediately. It gained 21.2 points at N8 .50, 21.8 at N4 .50 and 16.5 at N4 .60. The early comparison largely answered the previous review's timing question. By token 5,120, before X lowered anything and while KV was identical, 31.2% of XW answers were right and closed against 2.2% of X. The early intervention itself changes generation.

But XW lost 16.5 puzzle points at N8 .60 and 22 at N16 .50. The diagnosis also changed materially. Many otherwise correct grids failed parsing because the model omitted a comma before `"solution"`. The earlier broken-key explanation was withdrawn. This is evidence about a specific output failure, and a reason to retain answer-region measurements in the next test. XW remains a valuable intervention and benchmark. Its selection rule does not yet meet the user's requirement for a derived method.

(`RESEARCH.md`, XW row; `log.md` 22:02, 22:38, 23:03; `early228.txt`, `fmt228.txt`, `code/key231b.py`.)

#### Why this matters after three days

The user's latest instructions are unusually clear. The contribution must solve a problem inherent in mixed or changing state precision. Accuracy is the verdict. The proposed solution must follow from an explanation of changes in tokens, logits and errors. Existing methods using memory poorly are insufficient grounds for claiming a method contribution (`process/goal_sources.md`, 12-28 08:54, 09:48, 15:50, 21:44 and 21:48; `RESEARCH.md` Queue).

Three days of results narrow that problem considerably.

- **December 26.** Step 103c already showed the first-order price accounting for roughly .6 of measured damage on quiet plans but only .10–.15 on uniform 4-bit plans. The 07:33 entry explicitly proposed closed-loop growth, including feedback through the next rounding scale, and a per-head stability test. Step 116 again found that changing which tokens were priced could improve ordering without accounting for the size of the failures.
- **December 27.** Step 141 rejected the initial retention-based ordering and found little gain from choosing separately per text. Step 157a achieved .964 rank correlation for schedule damage, matched by bytes and exceeded by the simple state-last ordering. This was an early warning that a good aggregate ranking can leave the actual allocation decision unresolved.
- **December 28–29.** Step 200 reduced the targeted write-law discrepancy dramatically without improving read error. Step 201 found an unresolved +2.25 [0.0, 4.5] accuracy effect of the deployed correction across six cells. Step 214 established the competitive boundary. At .50 X beats the tested fixed-state PM-KVQ rivals. At .60 its leads over the mean-5-bit rival are 0, 4.5 and 2.5 points across N4/N8/N16, without a demonstrated lead across those settings. Step 239 now gives a concrete failure of the usual assumption that more precision reliably buys less damage.

(`E-0194/log.md`, 12-26 07:33 and 13:37, 12-27 03:11 and 04:54, 12-28 10:14 and 11:44, 22:14 and 22:41; r1679, r2114–r2117, r3066–r3067, r3214–r3219, r3291; `RESEARCH.md`.)

The weakest link has been **turning a known mechanism into a discriminating decision at the deployed operating point**. The project has generated plenty of ideas. The earlier closed-loop hypothesis was recorded, and the protected heads were remembered by p116. What was missing was an explicit check that the phenomenon an experiment isolates occurs in the schedule the method must improve. Step 236 exposed a second version of the same problem through the mismatch between its calibration masks and actual low-damage decisions.

Add one requirement to the experiment plan. Before expanding a mechanism into a score, show its exposure in the current schedule, the competing equal-byte action, and the observable predicted to change. That would have connected the December 26 clue to an actionable test sooner. The record does not establish that the earlier clue went unread.

#### The decisive test

#### 1. Establish what actually accumulates

Use several **non-repeated** recorded input sequences extending beyond the observed reversal, initially for exposed heads and the two positive controls. Replay the deployed write with the real preceding width and the actual transition time. Measure by time since transition:

- Fresh rounding error and its correlation with the accumulated error remaining after the exact update.
- Relative state error, next-read error and signed gain on the reference read.
- The distribution of scales and the fraction of small updates that disappear or reverse.
- Paired output KL in short and long windows, including confident tokens and the answer region.

There is a simple accounting identity worth using before choosing a model. If \(e_t\) is the state error, \(A_t\) the exact update's action on previous error for fixed inputs, and \(r_t\) the new residual from the deployed write, then

\[
\|e_t\|^2
=\|A_t e_{t-1}\|^2+\|r_t\|^2+
2\langle A_t e_{t-1},r_t\rangle.
\]

Summing these measured terms separates the survival of past error from fresh noise and coherent reinforcement or cancellation. It requires no assumption of independent noise. Project the same decomposition onto the next query where possible. The resulting method should predict **cumulative read damage over the scheduled residence time**, including the error inherited at a width change. A steady-state estimate alone can miss a reversal occurring after the next scheduled cut.

The evidence for this distinction is already on disk. For head 17 the periodic replay's late state errors at 4 and 2 bits are 18.04 and 5.17, while relative squared read errors are 1.986 and 1.641. For head 16 the corresponding reads are 1.737 and .478. State energy alone cannot explain the observed output ratio. Also, the 2-bit codec uses odd levels and dither, so the proposed explanation that narrower codes simply erase small components needs direct measurement (`longrun239.log`, `code/longrun239.py`, `E-0187/code/replay187d.py:79–85`).

The 03:45 explanation is plausible but preliminary. Its CPU replay repeats 256 inputs from one text. The earlier short replay and the correction-off comparisons do not isolate coherent bias. The researcher's withdrawal of that inference after p116 was appropriate.

This distinction also matters for originality. [Preserving Updates in Low-Bit Recurrent State Quantization](https://arxiv.org/abs/2610.15709) already identifies coherent rounding error, lost small updates and reversed updates, and proposes directional rounding. The stronger claim available here is that the preferred width can reverse **with residence time**, and that this changes a joint allocator's decisions. The live literature check and the project's k68 prior review support treating generic accumulation and replay-based KL pricing as existing ideas. Novelty of the proposed residence-time rule remains to be checked.

#### 2. Test an exchange before building another full price table

Freeze the predicted ordering of a small number of exchanges from the CPU observations. Include head 6 versus 75 at N8 .60, conditional on the measured prediction, and additional pairs selected without answer labels. Compare the following on identical held-out texts:

1. X's actual trajectory.
2. Exchange the two heads' complete width trajectories, maintaining the same bytes at every transition.
3. A simple control that protects the early layer wherever the same exchange permits it.
4. The corresponding choice from the fitted step-240 price, once available.

Keep the KV trajectory, write codec, starting state, reference and trigger times identical. Verify bytes with the existing ledger. For pairs with different predicted short- and long-window orderings, require the predicted crossover in paired output damage. Use a few deliberately predicted non-reversing pairs as controls.

The cheapest informative outcome is a repeatable reversal in the deployed range and a lower cumulative KL for the predicted exchange, with a paired interval excluding zero. Before generalizing, require it to improve over the simple layer preference on additional exposed heads. If only the two already protected heads reverse, stop this line as an allocator. If the effect transfers but the same layer-only exchange wins equally well, retain the simpler baseline and investigate what the price adds.

If it passes, turn the measured duration-dependent cost into a choice among feasible width trajectories, allowing direct skips. Validate the resulting plan against X, the best surviving step-240 plan and the fixed mean-5 PM-KVQ rival at N8 .60, with .50 as the second setting. Report the measured peak, paired natural accuracy, maths and puzzles separately, and output failures. Accuracy must remain outside the price.

#### 3. Continue step 240 as the strongest competing direction

Step 240 is well justified. Its masks include low-damage plans near X's ordering and vary KV alongside state. It addresses the measured weakness of step 236 directly. Keep its frozen rule and its stopping condition, including no third fit if it fails (`code/mk240.py`, r3410–r3425).

Its limitation is visible in the specification. Each calibration row applies a selected plan at one cut time. That can measure the damage of an allocation reached in one jump. It cannot establish whether reaching the same widths through different earlier widths and residence times produces the same damage. The paired trajectory test buys exactly that missing information.

I would choose step 240 alone if the exposed-head screen fails. It has already earned that position through the large-budget results of step 236. Conversely, a successful duration-dependent exchange would identify a mechanism that a more accurate static price can still miss.

The strongest other alternative is a write-codec change that prevents coherent accumulation. Its cheapest observation is the signed cross-term measurement above, with correction on and off, followed by a directional-rounding control only for heads showing persistent reinforcement. Step 200 makes another broad correction search unattractive without that evidence.

#### Speed and resources

The work can proceed concurrently. The CPU screen and schedule audit need no training or generation allocation. Step 239 consumed **2.33 GPU-hours** in total for 40 texts and 19 rows per text (`jobs.jsonl`, r3402–r3409). A smaller paired exchange screen should fit within roughly 1–2.5 GPU-hours on similar hardware, allowing for batching and sequence length. This is an estimate. The natural-answer comparison is a subsequent expense conditional on the screen.

One avoidable loss is established. The first step-235 replay used 100 launcher slots for groups of 19 despite the intended 95. Three runs consumed **0.6831 GPU-hours** before failure or termination. Five others were withdrawn before starting. The replacement launcher and whole-group check were already installed at 00:56 (`jobs.jsonl`, r3362–r3377; `log.md` 00:52; `code/k235.sh`, `code/refill235.py`). Make that group-size assertion common to every replay launcher. The earlier wrong end-rule runner cost seconds. I found no evidence sufficient to charge a material interval of idle cards or a duplicate completed accuracy experiment.

As of the 03:47 status record, all eight gs14 cards were occupied and 16 runs were active. The user permits all eight and continued Slurm use. Keep the paired diagnostic small and ready for the next available allocation. The greater speed gain comes from pruning hypotheses before a full price-table build.

The current step is valid for its stated calibration question. Its ability to settle a different question about the history of width changes remains open.

## D2 (direction)
- next: Finish Step 240a (r3410-r3425). Immediately on CPU (0 GPU-h), test whether the 4-bit > 3-bit > 2-bit reversal survives unrepeated 4K traces, correction-off (z), tumbling 8-write PW flush, and scale-factored decay; then compute closed-loop horizon-aware per-head prices P_CL(h,b,T_rem) for all 768 heads x 4 widths without a monotonicity clamp, validate P_CL for free on Step 240a's 1,440 rows against X and unclamped fit240, run Step 240b (including a mixed-KV checkpoint), and test paired accuracy at N8 .50 and N4 .60.
- why: Step 239 + k70 (GO/GO) identify a genuine, label-free, theory-grounded contribution—closed-loop writeback error pricing with non-monotone convex-hull width selection—where open-loop gradient prices (X, GGA+PW, STEPQuant) fail (Spearman .05 on 8 unseen sets; -23% to -29% KL gap at binding caps). By contrast, fit240 alone is non-novel empirical GPU fitting (k69) and risks hiding the 4-bit reversal under a monotonicity clamp; checking tumbling 8-write flush on CPU first ensures we do not build a pricing claim on a rolling-FIFO artifact already solved by PACE (2610.29545) / LRB (2610.15709).
- evidence: E-0194/log.md r3370 (Step 235: FK .905 vs X .05 on 8 unseen sets), read236b.txt (H vs X -29.2% at 8 MB, -23.1% KL / -43.1% rKL at .50 end; vs GGA+PW -56.2%), read239.txt (L0h16+17 6/4/3/2b = 9.8/419/138/53 nats, D4/D3 3.03x, D4/D2 7.88x; L0 = 85% of 4b damage), longrun239.log (CPU replay L0h17 0.44/18.04/10.22/5.17; c vs z worse at 4b on all 4 heads), RESEARCH.md (X ties GGA+PW @5 + PM-KVQ at .60 N4 75.2 vs 75.2), prior/k70/answer.md (GO/GO), prior/k70/near.md (2610.15709, 2610.29545), partner/p116.md
- test: 1) CPU unrepeated-trace replay (L0h16/17/9/19 + 4 deep heads): rolling c vs z vs tumbling-8 vs scale-factored decay; 2) CPU P_CL(h,b,T_rem) for 768 heads scored on Step 240a's 1,440 rows (0 GPU-h); 3) Step 240b held-out KL (40 texts, 2/4/6/8 MB + mixed-KV checkpoint + .50/.60 ends); 4) Paired accuracy at N8 .50 and N4 .60 vs X and GGA+PW @5 + PM-KVQ.; cost: 0 GPU-h CPU (~10 min) + ~2.5 GPU-h Step 240b + ~3.2 GPU-h N8 .50 & N4 .60 accuracy (conditional on KL pass)
- decide: If tumbling-8 flush collapses 4-bit error to <= 2 on unrepeated traces, adopt it as the hardware-friendly base (citing PACE/LRB) and re-score P_CL on it; if P_CL beats X by >= 15% KL at binding budgets without >10% regression at 2-6 MB and gains >= +3 pp (lower CI > 0) at N8 .50 or breaks the N4 .60 tie over @5, lock P_CL + non-monotone hull allocation and move to Charter deliverables (packed peak VRAM, fresh eval, 9B); if KL passes but accuracy gains < +3 pp, stop score-iteration and escalate to the user between locking Charter deliverables or lifting the pause on shared batch pooling (Step 203b).

### D2: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Let Step 240a (`r3410–r3425`) finish, then pivot immediately from empirical GPU-replay fitting (`fit240`) to a two-part, CPU-first test of the mechanism Step 239 just uncovered: (1) check on CPU (0 GPU-h) whether the 4-bit > 3-bit > 2-bit reversal survives a zero-extra-byte tumbling 8-write flush of the existing PW-8 queue and turning off 4-bit write correction; (2) derive and score a closed-loop, horizon-aware per-head price $P_{\text{CL}}(h, b, T_{\text{rem}})$ from CPU write replays (with the monotonicity clamp removed so heads can skip dominated widths like 4-bit), validate it for free on Step 240a's 1,440 on-path rows against `X` and `fit240`, and take the winning schedule directly to paired accuracy at N8 `.50` and N4 `.60` (against `X` and fixed GGA+PW @5 + PM-KVQ).**

#### Why this is the best way forward

1. **Step 235 + Step 236b + Step 239 finally uncovered a genuine, label-free, dynamic-state failure that no published allocator handles.**
   - Every published state allocator — GGA+PW (`2610.39931`), STEPQuant (`2609.38169`), LoReS (`2611.01864`), and our own `X` (`p164h`) — prices a state cut using an **open-loop, monotone** error proxy (snapshot rounding error × FP adjoint or width-independent gate lifetime).
   - Step 235 (`r3336–r3377`, 160 fresh puzzles in 4 unseen formats) showed that `X`'s gradient price orders 8 unseen head sets' accuracy loss at **Spearman .05** (vs plain replayed KL at **.905**, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5332)). Width rescaling alone (`width238.py`) failed (.21 vs accuracy, .48 vs KL).
   - Step 236b (`r3394–r3401`, [read236b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read236b.txt#L1-L45)) proved this mispricing matters at binding caps: at 8 MB freed, replay-fitted `H` cut held-out KL by **−29.2% [−42.6, −15.4]** vs `X` (173 vs 245 nats), **−56.2%** vs GGA+PW DP (396), and **−61.6%** vs layer-only `L` (452); at the `.50` end state (`HJ` vs `XJ`), it cut KL by **−23.1% [−29.0, −17.5]** (481 vs 626 nats; reverse KL **−43.1%**).
   - Step 239 (`r3402–r3409`, [read239.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read239.txt#L1-L13)) and [longrun239.log](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/longrun239.log#L1-L55) exposed the physical mechanism: **repeated writeback error accumulation makes width damage non-monotone**. Layer-0 heads 16+17 alone cause **9.8 / 419.2 / 138.2 / 53.2 nats** at 6 / 4 / 3 / 2 bits (`D4/D3 = 3.03× [2.65, 3.44]`, `D4/D2 = 7.88× [6.97, 8.87]`), and Layer 0 accounts for **85%** of uniform 4-bit damage (`P4/A4 = 0.151`). A 0-GPU CPU replay of the deployed write loop reproduces the exact ordering and timescale without fitting (L0h17 state error at 2–4K tokens: 6/4/3/2-bit = **0.44 / 18.04 / 10.22 / 5.17**; rounding once then exact = **0.0006** vs **0.23** at 128–256 tokens).
   - Prior check [k70/answer.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/prior/k70/answer.md#L1-L126) returned **GO / GO**: no published method prices width-dependent closed-loop writeback accumulation (nor permits non-monotone width jumps) under a shared state+KV cap.

2. **Why NOT just continue the current course (`fit240` GPU-replay fitting alone)?**
   - Prior `k69` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5355)) already warned that fitting per-head prices from random joint KL replays is **not novel** (published for weights in `2605.02404`, `2509.15455`, `2607.23047` and for KV in LoopKV `2611.04137`), and it costs ~10 GPU-h of replay per model.
   - Worse, both [sched179.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/sched179.py#L21) (`np.maximum.accumulate`) and `fit236.py` (`narrower is dearer`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5365)) enforce **monotone width costs**, which suppresses the exact 4-bit > 3-bit > 2-bit non-monotonicity Step 239 found.
   - Treating Step 240a as a **zero-extra-cost validation set and empirical ceiling** for a CPU-derived closed-loop price $P_{\text{CL}}$ gives us the best of both worlds: a principled, fast, model-transferable method (for 9B too) checked immediately against the empirical replay oracle.

3. **Comparison with the strongest unmeasured alternative — fixing the write codec itself (`G-97`, hardware-friendly, 0 extra bytes)**
   - In [c171](file:///login2-data/leesangjun/SJ/actquant/rloop/process/consults/c171/fable/answer.md#L15-L21), two hardware-friendly zero-byte write fixes emerge: (a) **tumbling 8-write block flush** of the existing PW-8 queue (folding 8 writes once every 8 tokens instead of re-quantizing the entire $128\times128$ matrix every token — cutting re-quantization rate by 8× and speeding up the state kernel) and (b) **scale-factored decay** ($r_i \leftarrow g_t r_i$ instead of shrinking entries before rounding, eliminating nearest-rounding pinning without adding forgetting). Additionally, [longrun239.log](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/longrun239.log#L10-L47) already shows that turning off write correction (`z` vs `c`) **reduces** 4-bit state error on all four tested Layer-0 heads (`18.04 → 13.34`, `22.67 → 18.40`, `6.93 → 4.80`, `4.17 → 1.97`).
   - **Critical novelty/validity check ([prompts/gap.md](file:///login2-data/leesangjun/SJ/actquant/rloop/prompts/gap.md#L11)):** Periodic buffered folding is already published in **PACE (`2610.29545`)** and **LRB (`2610.15709`)** (both on file in [near.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/prior/k70/near.md#L7) and `near_rest.md`, though omitted from `c171/PROMPT.md`). Per `gap.md`, if a simple/published codec fix removes the 4-bit reversal, then the reversal is an engineering artifact of rolling-FIFO writeback — and the fix becomes the stronger base before we measure what closed-loop pricing adds.
   - **Cheapest observation that could change the direction (0 GPU-h, ~2 min on CPU):** Run [longrun239.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/longrun239.py) on **unrepeated** long traces (2–4K actual tokens, not 256 repeated) for L0 heads 16, 17, 9, 19 and 4 sample heads from layers 4–23 under: deployed rolling FIFO (`c`), correction-off (`z`), tumbling 8-write flush, and scale-factored decay. If tumbling flush collapses 4-bit error from 18–23 to $\le 2$ (eliminating the 4-bit > 3-bit reversal), adopt it as the new hardware-friendly base (with PACE/LRB cited, not claimed as new) and re-run the closed-loop price $P_{\text{CL}}$ on that cleaner codec; if width mispricing persists, $P_{\text{CL}}$ + non-monotone convex-hull allocation stands on codec-independent ground.
   - *(Outside single-text: shared batch pooling `Step 203b` remains explicitly paused by the user 12-28 10:46, [goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L423), so not worth buying now.)*

#### Cheapest decisive test and decision rule

1. **CPU codec & physics gate (0 GPU-h, ~10 min):**
   - Run the unrepeated-trace write-rule check above (rolling `c` vs `z` vs tumbling-8 vs scale-factored decay).
   - Compute closed-loop read-error curves $E_{h,b}(t)$ on CPU for all **768 heads × 4 widths (6, 4, 3, 2)** on 4–8 unrepeated calibration traces, multiply by head read sensitivity $G_h$ (from existing `p164h` or 6-bit probe) to form $P_{\text{CL}}(h, b, T_{\text{rem}})$ **without monotonicity clamping**, and score it against `X` and unclamped `fit240` on Step 240a's 1,440 on-path rows (plus Step 235's 17 sets).
2. **GPU plan & accuracy gate (~5.5–6 GPU-h total):**
   - Run **Step 240b** (~2.5 GPU-h, 40 held-out texts) comparing `X`, unclamped `fit240`, and `P_CL` at 2/4/6/8 MB, the `.50`/`.60` end states, **and an intermediate mixed-KV checkpoint** (per [p116.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p116.md#L12) and [queue236.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/queue236.txt#L3), where `H` and `X` diverge by 1.5–2.0 MB of state while KV is still mixed).
   - If `P_CL` beats `X` by $\ge 15\%$ KL at binding budgets without regressing $>10\%$ at 2–6 MB, run **paired generated-answer accuracy** at **N8 `.50`** (discovery cell, 58.2% `X`, +8.3 pp puzzle headroom inside the wall) and **N4 `.60`** (consequential rival cell, where `X` currently ties fixed GGA+PW @5 + PM-KVQ at 75.2 vs 75.2; ~3.2 GPU-h total, 2 seeds each).
3. **Decide:**
   - **If `P_CL` beats `X` in held-out KL ($\ge 15\%$) and gains $\ge +3$ pp (lower CI $> 0$) at N8 `.50` or breaks the N4 `.60` tie over @5:** lock `P_CL` + non-monotone lower-convex-hull dynamic allocation as our D1 contribution, then move directly to the Charter deliverables (shared-slab measured peak VRAM, locked fresh items, Qwen3.5-9B transfer).
   - **If `P_CL` matches `fit240` in KL ($\ge 15\%$ better than `X`) but gains $< +3$ pp in accuracy (even with tumbling flush if it passed the CPU gate):** single-text precision allocation on this benchmark is saturated near `X`'s frontier; stop score-iteration, report the mechanism + `P_CL` KL win honestly, and escalate to the user to choose between locking the Charter deliverables on `X`/`P_CL` or lifting the 10:46 pause on shared batch pooling (`Step 203b`).
   - **If `P_CL` fails to beat `X` on Step 240a's rows while unclamped `fit240` succeeds:** single-head CPU replay misses cross-layer/cross-head propagation (as Layer 0 feeds layers 1–23); measure `G_h` via 6-bit/4-bit layer-conditioned probes before retrying `P_CL`, or pivot to the tumbling-flush codec + `X`.

---

#### Progress

#### Last six hours (12-28 21:45 → 12-29 03:45) and three-day context (12-26 → 12-29)
- **Last chosen direction (`1228-2145`, chosen 21:59: D1's core = Step 227 given-text replay + free split of Step 224 `XW`):**
  - *Established (major progress):*
    1. **Cleanly retired early-`W` (`XW`) as a method:** Step 224 (`r3285–r3326`) + free split (`early228.py`, 22:02) proved `XW`'s +21.2 pp gain at N8 `.50` (+16.5 at N4 `.60`) came from early 2-bit cutting itself (+29.0 closed-and-right by token 5,120), **not** from freed KV bytes — but `XW` severely damaged long puzzles (**−16.5** at N8 `.60`, **−22.0** at N16 `.50`), breaking both solving (`open230.py`: right grid in 6/32 vs 26/32 unended losses) and JSON punctuation (`key231b.py`: missing comma before `"solution"` in 23/28 cases). Combined with `tok226.py` (maths gain is purely ending re-checking earlier) and `c167` (no label-free score can sign a beat-the-original gain), the "positive-value early cut" trap was closed without wasting GPU-h on D3's 1.6 GPU-h control or right-rate scores.
    2. **Settled the divergence form:** Steps 227, 229, 234, and 235 (`r3314–r3377`) systematically falsified six custom divergence/entropy heuristics (`DS`, `RK`, `CX`, `OP`, `SO`, `DH`) on 160 fresh puzzles in 4 unseen formats and 8 unseen head sets: plain replayed forward KL (`FK`, LoopKV's score) already predicts accuracy loss at **Spearman .905** and picks the optimal equal-byte set (`Y` 81.9% vs `J` 49.4% vs `U` 14.4%, `Y - J = +32.5 [24.4, 40.6]`).
    3. **Exposed the real pricing failure and its physical cause:** `X`'s open-loop gradient price scored **Spearman .05** on those 8 unseen sets; Step 225 (`r3310`) showed 4-bit is unsafe on the 98 dear third-quarter heads (**−24.5 [−31.5, −17.5]**); Step 236b (`r3394–r3401`) showed a −23% to −29% KL gap at binding caps; and Step 239 (`r3402–r3409`) + [longrun239.log](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/longrun239.log) isolated the non-monotone 4-bit > 3-bit > 2-bit repeated-writeback mechanism (Layer 0 = 85% of 4-bit damage).
    4. **Completed Step 214 (`.50`/`.60` baselines):** `X` leads all fixed GGA+PW + PM-KVQ baselines by +11.5 to +19.0 at `.50`, **but has no shown lead at `.60` over fixed GGA+PW @5 + PM-KVQ** (N4 `0.0 [-6.7, 6.7]`, N8 `+4.5 [-1.2, 10.2]`, N16 `+2.5 [-2.9, 7.9]`, [RESEARCH.md](file:///login2-data/leesangjun/SJ/actquant/rloop/RESEARCH.md#L27)).
  - *Left open / never tested:* Whether the −23% to −43% KL reduction at binding caps actually translates into generated-answer accuracy gains (especially breaking the `.60` tie with @5), whether tumbling 8-write flush removes the 4-bit reversal, and all Charter deployment deliverables (equal measured packed peak VRAM, fresh locked eval, Qwen3.5-9B transfer).
- **Three-day arc & root cause of slowness:** Over 12-26 → 12-29 the project went from hand-staged joint lowering (`JK`/`JKA`), to the unified queue `X` (`Step 179`), to ruling out added forgetting and positive-value scores, to pinpointing why `X`'s open-loop price fails at binding caps. The chain was weakest at **treating the state codec as a static, monotone perturbation** (inherited from weight/KV PTQ and enforced in `sched179.py` and `fit236.py`) and **not testing accuracy impact early enough** — spending ~33 GPU-h in this 6-hour window refining replay diagnostics without yet checking whether a 25% KL win moves `.50`/`.60` accuracy.

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

Out of **33.17 GPU-h** completed since 21:45 (`jobs.jsonl`, 115 launches):
1. **Launcher/spec mismatch failures (`0.69 GPU-h` lost):**
   - `r3311–r3313` (0.003 GPU-h, 22:14): failed in 4 s because `run179w.sh` does not support `joint187` (needed `k194.sh`).
   - `r3362–r3364` (0.683 GPU-h, 00:52): Step 235b parts 1–3 died/cancelled because `k207.sh`'s default 100 slots overrode the spec's 95 slots, splitting 19-row text groups across two fills (re-run as `r3370–r3377`).
   - *Why & one fix:* Launchers do not validate spec `driver` or `slots % group_size == 0` before execution. Add a 5-line pre-flight assertion in `send.sh` / runner wrapper checking `driver` compatibility and `mf % group_size == 0`.
2. **Off-path sampling + monotonicity clamp in Step 236a/b (`14.4 GPU-h` requested across `r3378–r3401`, redone as Step 240a `r3410–r3425`):**
   - Step 236a's random masks sat at median 180 nats, making 6-bit look free and causing `H` to lose by +68% to +339% at 2–6 MB in Step 236b; simultaneously, `fit236.py`'s `'narrower is dearer'` clamp hid the 4-bit > 3-bit reversal until post-hoc residuals were checked.
   - *Why & one fix:* No check that training-mask KL covers the target-plan KL regime before launching 16 parts, and a hard-coded monotonicity assumption in `fit236.py` / `sched179.py`. Check 1 smoke part's KL quantiles against `X`'s target-plan KL before full launch, and remove monotonicity clamps in `fit240.py` and `sched179.py` (letting the lower convex hull skip dominated widths).
3. **Prior art omitted from `c171/PROMPT.md` (0 GPU-h lost, prevented before launch):** PACE (`2610.29545`) and LRB (`2610.15709`) — already on file in `prior/k70/near*.md` — were omitted from `c171/PROMPT.md` item 5, causing Fable and Gemini to propose tumbling 8-write flush as novel. Fix: auto-populate consult `PROMPT.md` prior-art lists from the latest `prior/k*/near.md` top entries.

---

#### Material Uncertainties

- **Unrepeated traces:** [longrun239.log](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/longrun239.log) repeated a 256-token recording 16× to 4,096 writes; periodic key repetition could artificially amplify or alter pinning/erasure timescales relative to real 4K–8K non-periodic generation.
- **KL-to-accuracy translation:** Step 236b cut `.50` end-state KL by 23% (reverse KL 43%), but accuracy gains at N8 `.50` and N4 `.60` remain unmeasured (and `c171` forecasts span +0.8 to +5.3 pp).
- **Step 240a (`r3410–r3425`) and `balance239.py` are still running:** Neither is invalid (`r3410–r3425` provides the exact on-path validation set needed for `P_CL` and `fit240`), so `blockers` is empty.
- **Charter deliverables still open:** Measured packed peak VRAM (shared state slab), locked fresh evaluation items, and Qwen3.5-9B transfer have not started.

## D3 (direction)
- next: On the CPU harness longrun239.py add a block-merge arm (round the state every 8th write, the 8-write queue merged at once; also 4 and 16), a frozen or reference-tied scale arm (2610.15139's fix), and a print of the row/column scales over the writes; use recorded writes of at least 8 real texts and include the 98 dear third-quarter heads. Let step 240 finish as the test bed for any price.
- why: Step 239 shows the low-bit state settles at a noise level above its own signal (read error over true read 1.6 to 2.0 at 2 to 4 bit, worse than deleting the head), made by rounding at every write and not by the error at the cut. A price can only route around that level; rounding less often can lower it at the same bytes, and it is a derived handling of state lowering with no added forgetting, as the user asked.
- evidence: longrun239.log (L0h17 state error 0.44 / 18.0 / 10.2 / 5.2 and read error .04 / 1.99 / 1.81 / 1.64 at 6 / 4 / 3 / 2 bit); heads239a (rounding once .0006 vs every write .23); step 239 r3402-r3409 (9.8 / 419 / 138 / 53 nats; layer 0 = 85 % of uniform 4-bit damage); step 225 r3310 (98 heads: 3 bit -36.5, 4 bit -24.5); step 236b r3394-r3401 (X loses 23-29 % at 8 MB and the .50 end state); step 214 (no lead at .60 over mean-5); c171/mine.md (price forecast 626 -> 420, +4 points); arXiv 2610.15139 abstract
- test: CPU: relative read error at tokens 1,024-4,096, deployed write vs merge-every-8 vs frozen scale, at 4 and 3 bit, same bytes; then GPU paired replay of step 239's cells with the winning rule; cost: CPU about 10 minutes plus one short recording run; then about 5 GPU-h for the step 239 cells, 0.7 GPU-h for the fork of the 98 heads at 3 bit, about 3 GPU-h for N8 .60 two seeds
- decide: if merge-every-8 cuts the read error 3x or more at 3 and 4 bit and beats the frozen-scale arm then rerun step 239's cells and the 98-head fork with it and test X + rule at N8 .60; if the frozen scale does as well then adopt it in all arms as published and keep the level price as the candidate; otherwise build the closed-loop level price alone and judge it on step 240's held-out rows

### D3: the reviewer's whole analysis (read it all before choosing)

#### Research review 1229-0345

#### Recommendation

**Treat step 239 as a fault of the write rule first and a fault of the price second. Test on the CPU harness you already have whether rounding the state less often removes the build-up at the same bytes, before building the level price alone.**

**What step 239 really shows.** `longrun239.log` reports the squared state error over the state's own energy after 2,048 writes, and the read error beside it:

| L0 head 17, deployed code | State error / state energy | Read error / true read |
|---|---:|---:|
| 6 bit | 0.44 | 0.04 |
| 4 bit | 18.0 | 1.99 |
| 3 bit | 10.2 | 1.81 |
| 2 bit | 5.2 | 1.64 |

A head whose read error exceeds 1.0 is worse than a head that is deleted. So this is not only "4 bit is mispriced": at every width X actually ends in (2 and 3 bit), these heads carry more noise than signal. The gain column shows the signal mostly survives (slope −0.09 at 4 bit), so the damage is added noise, not lost content.

**Why the write rule has the larger ceiling.**
- **The price can only route around the level.** A level price makes heads jump 6 → 3 or 6 → 2. X already never puts heads 16 and 17 at 4 bit (p116), and the lead's own forecast for the price is 626 → 420 nats and +4 points (`c171/mine.md`).
- **The level itself is set by how often you round.** Rounding once and then writing exactly gives a read error of .0006 against .23 (heads239a, 4 bit). The lead's formula is level = noise a write × life of the noise. The number of rounding events is a third factor nobody has moved.
- **The engine rounds at every token although it already holds a queue of 8 exact writes** (`c171/PROMPT_body.md` line 1). Merging the 8 queued writes in one rounding every 8 tokens makes one eighth the rounding events at the same peak bytes. If noise per event is roughly independent of update size, the level falls about 8 times.
- **It may also cover the other known failure.** A merged update is larger than the step more often, so fewer small writes are lost. That is the "weak writes" problem the write correction exists for (log 12-28 08:03).
- **It fits what the user asked for.** It is a finding about lowering state bits and how it is handled (08:41), it is derived rather than hand-set (07:54, 07:58), and it adds no forgetting. `c171` question 2 already asks for "changing the write itself so noise does not pile up at the same bytes".

**The cheapest decisive test (CPU, minutes).** `longrun239.py` runs 48 jobs × 4,096 writes in about 2.5 minutes. Add two arms and one print:
1. **Arm m8:** round only every 8th write, merging the queue at once (and m4, m16 for the slope).
2. **Arm f:** row and column scales frozen at the cut, or tied to the unrounded reference. This is the published fix of 2610.15139 and the rival to beat.
3. **Print the scale of heads 16 and 17 over the writes at 4 bit.** If the scale grows with the error, the mechanism is the published scale–state feedback, not a new one.

Use recorded writes of at least 8 real texts, not one text repeated. Repeated inputs repeat the keys, which overstates "directions no key touches". Include the 98 dear third-quarter heads of step 225 (3 bit −36.5, 4 bit −24.5 puzzles), because they are where X really loses.

**What each outcome changes.**
- **m8 cuts the read error at tokens 1,024 to 4,096 by 3 times or more at 3 and 4 bit:** rerun step 239's cells with the rule (419 nats for heads 16 + 17 at 4 bit, 852 for all at 4 bit). Then one fork of the 98 heads at 3 bit, then X against X + rule at N8 .60, where X has no lead over the mean-5 rival (step 214).
- **Arm f does as well as m8:** the fix is published; use it in all arms and keep the level price as the contribution candidate.
- **Neither helps:** the lifetime account is wrong as stated; go on with the price-only route against step 240's rows.

**Against continuing unchanged.** Step 240 (r3410 to r3425, running) is valid and should finish: its rows are the test bed for any price. But step 240 only corrects X's price where rows contradict it. It cannot lower the level the end state sits at.

**Strongest alternative nobody has measured.** That is arm f above; the scale print costs nothing and decides whether it is worth a GPU run.

#### Progress

**Six hours (21:45 to 03:45).** About 16 steps ran, most with a frozen rule and a forecast written first.
- **Step 224 (XW) pays, but is not a method.** N8 .50 79.5 against 58.2 (+21.2 [12.8, 29.8]); N4 .60 91.8 against 75.2. It costs long puzzles (−16.5 at N8 .60, −22.0 at N16 .50), and the free split showed the gain is the early cut itself (+29.0 [24.0, 34.2] by token 5,120).
- **Step 214 is complete.** At .50 X leads every rival at every length; at .60 the mean-5 fixed state stays 0.0, +4.5, +2.5 behind, no lead shown.
- **No new score form survived.** Step 227's frozen primary failed (1.07, needed 2). Entropy passed the hP / hQ forecast, then none of six forms passed step 234. On step 235's eight unseen sets plain forward KL scored .905 against .952 for the best new form.
- **X's gradient price is right where damage is small and wrong where it is large.** It orders the unseen sets at .05 (step 235), yet beats the fitted price by 68 to 339 % at 2 to 6 MB and loses by 23 to 29 % at 8 MB and at the end state of .50 (step 236b).
- **Step 239 found the mechanism.** Heads 16 + 17 of layer 0 cost 9.8 / 419 / 138 / 53 nats at 6 / 4 / 3 / 2 bit, and layer 0 makes 85 % of the uniform 4-bit damage.

**The last chosen direction** (step 227, then D3's control if needed).
- Established: likelihood loss on given text cannot separate harmful from harmless cuts, also at recall tokens.
- Established: D3's control was answered for free by early228.py.
- Left open: why harm tracks lost certainty. Step 239's noise level is the first account that could explain it; nobody has yet checked it against the nine sets.
- Never tested: 2612.12939's horizon correction, owed since the 15:45 review.

**Three days and root cause.** From 12-26 to 12-28 the project searched for a better price of a cut while taking the cut's damage as given. Step 213 (state loss grows 1.45 times over 10K tokens, KV flat), step 225 (4 bit not safe) and step 236b (price fails where damage is large) are all the same fact seen from the price side: the state's error is a level reached in closed loop, not an error made at the cut. The chain was weakest at cause → idea: the codec was held fixed while the score was varied nine times.

#### Records and time

- **A record on file bears on the novelty claim.** The log cites 2610.15139 three times as "known in kind" (lines 826, 2058, 4718). Its abstract says INT4 that keeps recall early "destroys it a thousand steps later", that a learned allocation collapses onto the first layers, and that tying the scale to a reference removes the norm explosion but recovers only 1.8 of 5.4 nats. That is step 239's time course and layer-0 finding. What may still be yours is the reversal in width (fewer bits end with less error), the lifetime account, and a write rule for mixed, changing precision. The 03:45 entry's "to check: prior work" should start there.
- **Step 236a → 236b bought a partly foreseeable answer (about 14 GPU-h requested).** The fit rows cost 180 nats at the median; the plans it then ranked cost 10 to 40. The fit called 6 bit free and lost by 68 to 339 % at 2 to 6 MB. The one change: before a fit is sent, print the damage range of the training rows beside the range of the plans it will rank.
- **Launcher slips cost little.** r3362 to r3369 died on a slot default (parts 1 to 3 ran up to about 50 minutes), and r3311 to r3313 used the wrong runner (seconds).
- **Four readings were corrected within the hour by partner reads** ("keys broken", "the deduction survives", "additive", "not bias"); no GPU time was lost.

#### Uncertainties

- I did not read the codec far enough to confirm that the scales are recomputed at every write; the scale print settles it.
- I read only the abstracts of 2610.15139 and 2609.39185. My search found no work on deferred or block merging of a quantized recurrent state, but that is one search, not a prior check.
- Block merging at equal bytes means the queue holds 1 to 8 exact writes instead of always 8. If the newest 8 must stay exact, it needs a queue of 16, about 2 KB a head more.
- The 8-times forecast assumes noise per rounding event does not grow with the size of the merged update; m4 and m16 test it.
- The replay behind the table is one text with inputs repeated, four heads.
- I ran no code and wrote nothing.

Sources:
- [When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization (arXiv 2610.15139)](https://arxiv.org/abs/2610.15139)
- [Low-Discrepancy Dither for Quantized Recurrent State Caches (arXiv 2609.39185)](https://arxiv.org/abs/2609.39185)
- [Quantizing Recurrent Language Models Is Easier Than You Think (arXiv 2611.01864)](https://arxiv.org/pdf/2611.01864) (search result only, not opened)


## The researcher's choice
{"review": "process/review/1229-0345", "time": "2026-12-29 03:57", "chosen": "D1 D3", "why": "D1: the reversal is so far shown on heads X never puts at 4 bit and on one text whose 256 inputs repeat; it must hold on non-repeated writes and in heads X does lower (0:6, 2:11) before a price is built on it. D3: its CPU arms (scale frozen at the cut = 2610.15139's remedy, scale printed) tell whether our build-up is their scale feedback; its merge-8 rule is NOT a candidate of ours: PACE 2610.29545 and our E-0187 Q9 have it (KL halved, answers -1.7 [-4.1, .6]); it is run only as a diagnosis. D2's order (codec check first, then a price from closed-loop curves without the monotone clamp, scored on step 240a's rows) is taken as the way to build the price; its accuracy cells N8 .50 and N4 .60 follow only after the frozen rule of 240b passes. Step 240 goes on unchanged.", "test": "(1) record 2,048 to 4,096 real consecutive writes of a few texts, replay all widths for heads 0:16, 0:17, 0:6, 2:11, 0:9, 0:19 and exposed heads of layers 4 to 23 with arms deployed / correction off / scale frozen / merge 8, print the scales; (2) on step 240a's rows: does a build-up price beat X's price; (3) equal-byte trajectory exchange on held-out texts, only if an exposed head reverses"}
