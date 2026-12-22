# E-0187 step 6b: why does the model go on after it has the right grid? (plan for review, 2026-12-22)
Known (step6a_text.md, exploratory): about 2/3 of HX's extra Zebra length comes after the running grid is already right; false statements are not more frequent; the
extra text repeats cells already right. Closing (</think>) at the model's own close point is not suppressed in HX (step 4), so this is about the thousands of tokens before it.
## Hypotheses
- H-STORED: at the solved point the state already holds an error made earlier (what is settled / checked is not in the text as such). Exact updates from there on do not help.
- H-ONGOING: errors of the writes after the solved point keep restarting the search. The state at the solved point is good enough.
- H-TEXT (rival): the text written so far (messier under HX) causes it. Then even an exact state on the same HX text goes on for as long.
- H-SAMPLE (rival): selection: texts chosen because they were long regress when resampled. Handled by resampling HX itself, on both HX and exact texts.
## Design (identical prefix; only the state differs)
Prefix = text up to the solved point (first point with >= 80 % of cells right and none wrong; code/textfail187.py). 30 Zebra items x 2 prefixes (HX's text and the exact
arm's text of the same item), chosen at random among items solved in both arms with a solved point in [500, 8,000]; termination is not a criterion.
Arms from the solved point, free generation, 4 sampling seeds shared across arms, horizon 4,096 new tokens:
- EX: exact state all along the prefix and after. HX: the deployed state all along and after. ST: the deployed state up to the solved point, exact updates after (existing action stopq).
240 rows per arm.
## Outcomes (freeze after review; bootstrap over items, 10,000)
R = tokens to </think>, truncated at 4,096 (mean), and the share closed. Per prefix source.
- HX - EX <= 0 or CI across 0 on both prefixes: H-TEXT (state error after the prefix is given does not matter) -> the target is what makes the text messy before.
- HX - EX > 0: state error matters at fixed text. Split: STORED share = (ST - EX) / (HX - EX); >= 0.67 with CI above 0.5 -> STORED; <= 0.33 with CI below 0.5 -> ONGOING; else both.
- EX on HX text minus EX on exact text = the text's own effect.
## What each result changes
STORED: the error to price is the accumulated error in what is read (E-0186 addendum C: successive write errors add up, 1.7x), at reads after a conclusion; next, find which
stored component, by the future-read decomposition at this point. ONGOING: per-write error matters; the write rule is the target. TEXT: go back to the first 2,000 tokens.
## Limits
Zebra only; solved point by regex; one plan (HX1017 + quad), one model. An allocation or codec follows only after this.
## Cost
720 rows x (prefix ~2,000 forced + up to 4,096) on L40S, ~2 GPU-h. Used ~32 of 36; raise to 40. Smoke 1 item first.


## Ideas round i3 (blind authors' answers)

### decision
## Evidence

Huang et al. allocate GDN state widths using quantization residuals and sensitivity to future prediction loss. On Qwen3.5-4B/9B, adding PW-S8 to GGA@4 reduces mean generation length by 32.32%/36.77%. At similar storage, GGA@4+PW-S8 beats GGA@5 by 2.61/0.41 accuracy points. They measure repetition, truncation and natural termination, leaving the intervening reasoning error unidentified. [GGA+PW, Figures 6–11 and Tables 7–8](https://arxiv.org/pdf/2610.39931).

Tyagi et al. distinguish distorted clues, unsupported assumptions and propagation of earlier incorrect conclusions in grid-puzzle reasoning across models including GPT-4 and Llama-2. Their taxonomy provides observable error events without identifying their recurrent-state cause. [Table 2 and §3](https://aclanthology.org/2024.emnlp-main.1111.pdf).

Our evidence separates prediction fidelity from successful reasoning.

- At equal 6,997,760 bytes, Q9 reduces forced-window KL from 0.0213 to 0.0089 on T, yet increases caps by 3.3 pp [1.1, 5.5]. Every Q9-only accuracy loss involves a cap. Exact periodic loops are absent (`question.md:15,38,50`).
- Exact state solves 35 of 37 Q9-only caps. All-8-bit recovers 6.9 accuracy points over HX at higher memory. HX already has higher integrated closing propensity than exact on Q9-capped texts (`question.md:45,50,55`).
- Zebra accounts for the demonstrated lengthening. MATH mean lengths are effectively unchanged (`facts.md:10`).

**Concrete case.** On Zebra `187175`, seed 349176, the correct grid assigns Carol to house 1 and Eric to house 2. HX produces a JSON grid with those names reversed, also reverses the vacation assignments, then continues generating. Exact finishes correctly at 11,734 tokens and A8 at 8,156. Both HX and Q9 reach 16,384. This establishes an incorrect binding before the cap. Whether the binding was previously correct remains unmeasured.

Sources under `E-0187/out/` on the storage path in `facts.md:14` are `s2/HX_s2f_00.jsonl:26` and `ex/ex_00.jsonl:26`, comparing generated name tokens 47790/90058 against the exact grid and gold. Scores are in `E-0187/results/pu_{HX,Q9,EE,A8}_zebra.jsonl:176`.

## Gap

**Does recurrent-state corruption make the model abandon a deduction it has already established correctly, forcing it to search the same logical alternatives again?**

That would explain nonperiodic, lengthy reasoning despite locally normal closing propensity. It would also distinguish two allocations that preserve average predictive fidelity equally but differ in their ability to preserve established bindings across intervening reasoning.

The distinction matters for the per-head width cost (`question.md:4`). Existing recall-information modeling reduces to weighted readout MSE under its assumptions, and per-head rollout exit pricing proved prohibitively expensive (`tried.md:28,40`). Neither identifies which read invalidates a deduction.

HX has 68 capped Zebra outputs among 546. Perfect recovery of those alone bounds improvement at **12.45 Zebra accuracy points**. Exact-state accuracy exceeds HX by 8.1 points. The measured Q9−HX paired accuracy interval spans −3.5 to +1.3 points, approximately ±2.4 points of uncertainty at this sample size (`results/stage2_fresh.json:65–77`, `question.md:38,50,55`). The recoverable share attributable to abandoned deductions and the noise of a cheaper semantic scorer are unknown.

## Hypothesis

At a later use of a previously established binding, query-aligned accumulated state error changes the preferred entity or value. The model admits an already eliminated alternative, detects the resulting inconsistency and reopens the search. A small error at this decision can consume thousands of tokens. Larger errors elsewhere can leave the logical search unchanged.

This predicts that restoring the corrupted read **at reuse** will preserve the binding and improve subsequent correct completion. The strongest rival is incorrect initial inference or clue interpretation. Under that account, later reads faithfully reproduce an already defective reasoning history. Repair at first acquisition should outperform repair at reuse.

### Cheapest discriminating measurement

1. **Establish incidence without GPU work.** Blind the four archived arms and their outcomes. Annotate explicit, unconditional house–attribute assertions in textual order. Represent each as a `(house, attribute, value)` triple. Exclude hypotheses, quoted alternatives and assertions inside explicitly conditional branches. Use the gold grid and clues to distinguish first incorrect assertion, first reversal of a previously correct assertion, and repeated verification without reversal. Double-annotate independently and report disagreement. Start with `187175` and the 37 Q9-only caps alongside their paired trajectories, then establish prevalence over all 546 Zebra items without conditioning on termination (`facts.md:14–18`, `question.md:38`).

2. **Locate the decision prospectively.** On separate calibration puzzles, identify the first subsequent explicit use of each correctly established binding from the prefix alone. At the first token distinguishing the correct value from an incompatible one, replay identical prefixes with compressed and exact state. Record the signed correct-minus-incompatible logit difference before sampling. Include successful uses. Choosing positions exclusively because a reversal occurred would bias the comparison.

3. **Intervene.** At that decision, replace only the GDN read output with the exact-state read reconstructed on the identical prefix, retaining compressed stored state and KV. Resume ordinary compressed generation with paired randomness to the original cap. Compare against unchanged generation, the same intervention at first acquisition, and an equal-energy random read correction. Record immediate binding correctness, subsequent reopening, cap and graded accuracy. Use one-item smoke testing, then size the paired experiment from observed runtime within 64 GPU-hours. Preserve the 16K cap (`CHARTER.md:116–123,135–136`, `user_words.md:147`).

4. **Falsification.** Reject the reuse mechanism if reversals are too infrequent to explain meaningful cap damage, or if exact reuse reads restore the binding without reducing subsequent reopening and improving correct completion. Prefer the rival if acquisition repair alone recovers these endpoints. Report paired item-level intervals and retain an inconclusive verdict when they cannot discriminate.

The candidate state quantity, conditional on this test succeeding, is the **signed displacement of the correct-versus-incompatible binding decision caused by compressed reads at reuse**. Its predictive value must beat ordinary readout error on independent histories.

## Idea decision

Stop at measurement. The recorded case establishes a wrong grid, but does not yet establish loss of a previously correct deduction. A width-cost proposal based on that distinction would currently assume its central mechanism. No width swaps or codec changes are warranted (`facts.md:2,17–18`, `gap.md:28–34`).

### design
I could not read the free-generation texts directly: they are stored only as token ids, and decoding them needs a tokenizer run, which this read-only pass does not allow. So I stop at the gap, the hypothesis and the test that tells the explanations apart. I propose no method yet.

# Why state error makes answers run long — E-0187, structural-change angle

**Already chosen by every method so far.** Each tried method stores a dense GDN state in a code that is re-encoded on writes. Each then picks the same thing: the bit width of each head, plus that code's rounding rule or commit period (HX1017, quad dither, PW, Q9 deferral, the Weyl dither from 2609.39185, stochastic rounding (SR)). `tried.md:31-34,47-49`, `question.md:3`. Head-group swaps are also out (`user_words.md:153`, `facts.md:2`).

## 1. Evidence

**Our records (634 fresh items, same seeds)**
- **Accuracy and caps:** exact state 92.4 % accuracy with 7.4 % of answers hitting the 16K token cap; HX 83.8 % / 14.5 %; Q9 82.0 % / 17.8 %. Answers that finish but are wrong: 0.2 / 1.7 / 0.2 %. The exact state solves 35 of the 37 items only Q9 caps (`question.md:50`).
- **Length on the 501 items all three arms finish:** exact 4,476 tokens, HX 5,590, Q9 5,755. Accuracy there is 99.8 / 98.6 / 99.8 % (`question.md:50`).
  - State error makes the reasoning longer, not wrong.
- **Q9 lowers the measured error but not the length.** Q9 halves forced-window KL (T: 0.0213 → 0.0089) and cuts read error at wide heads (4-bit 0.46×, 8-bit 0.13×). At 2-bit heads it is 0.94× (`question.md:15`).
- **All heads at 8 bit (about twice the bytes) recovers it:** length −1,550 tokens vs HX, and only −195 [−405, +10] vs exact (`question.md:55`).
- **Closing tendency on own text:** HX's integrated hazard of `</think>` is +0.95 [+0.62, +1.28] above exact. Q9's is +0.10 [−0.24, +0.41] (`question.md:45`).
  - So Q9 closes about like the exact model, yet runs as long as HX.
- **The 2-bit error is not what the accumulation model predicts.** The replay gate predicted a Q9/HX ratio of 1.81 at 2-bit heads; the measured ratio is 0.94. Every other width matched within 1.25× (`question.md:30`).
  - So at 2 bits, the error is not mainly rounding noise piling up step by step.
- **Scale:** in HX, 421 of 768 heads are at 2 bits (`question.md:51`).

**Published**
- **Lotfi et al., arXiv 2606.00206** (DeepSeek-R1-Distill 1.5–14B and QwQ-32B; AWQ/GPTQ W3/W4, FlatQuant W4A4KV4):
  - Quantization lengthens chain-of-thought; across 28 model–quantization pairs, accuracy loss and length increase correlate at ρ = −0.73 (Sec. 4.1).
  - On MATH-500 under AWQ 3-bit, 139 of 265 errors (52 %) reach the right answer and do not commit to it (Sec. 4.2).
  - Per-token KL between the quantized and BF16 models tracks next-token entropy (ρ = 0.92). The high-KL tokens are "Wait", "But", "Alternatively" (Sec. 4.3).
  - They call their mechanism "intuition…, not a complete causal explanation" (Sec. 6).
  - Their fix, a logit penalty on those marker tokens, is a sampler knob. The charter fixes the sampler (`CHARTER.md:87`) and rules out knobs (`CHARTER.md:69`).
- **KV-eviction studies:** Liu et al., arXiv 2512.12008 (abstract): "eviction strategies at low budgets can produce longer reasoning traces". AbridgeKV, arXiv 2610.20641 (abstract): a model never trained on a cache with entries removed "generates longer, often up to the length limit."
- **Not published anywhere I found:** recurrent-state quantization causing this lengthening, or which kind of error drives it.

## 2. Gap

**Question.** Does state error lengthen reasoning by damaging what the model can retrieve? Or does it add noise without regard to content, at the uncertain fork tokens where the model decides whether to hesitate?

**Why the evidence leaves it open.**
- The published account (Lotfi) is untested intuition, on weight quantization only.
- Our own records cut against the simple noise reading: Q9 has lower KL and a near-exact closing hazard, yet runs as long as HX.
- Our records also rule out the obvious content account in its accumulation form: Q9 cuts rounding events about 9× and changes nothing at 2 bits.

**Gain in goal units.** The ceiling is exact vs HX: +8.7 pp accuracy [6.3, 11.2] and −7.1 pp caps (`question.md:50`). The cheapest scorer, paired over 634 items, has a CI half-width of about ±2.4 pp. How much of the ceiling an equal-byte design can recover is unknown.

## 3. Hypothesis

**H (mine): lost recall of old content.**
- The 2-bit heads' representation floor blurs content written long ago: prompt clues and early deductions.
- The model notices it cannot recall them and re-reads or re-derives them through the full-attention layers. It stays correct, but slow.
- Why this fits the records:
  - Finished-wrong answers stay near 0.2–1.7 %.
  - Q9 cuts error that accumulates step by step and recent-window KL, and neither moves length.
  - 8 bit everywhere removes the floor and the excess length.
- On this reading, the error to target is in reads of old writes at the moments the text goes back to them. Average forced KL is the wrong target.

**R (rival): content-free noise at forks.**
- Zero-mean logit noise raises the probability of minority tokens. For i.i.d. noise with variance σ² per logit, a second-order expansion gives E[Δp_i] = σ²·p_i·(Σ_j p_j² − p_i).
  - Any token with p_i below the collision probability Σ_j p_j² gains. Hesitation markers and `</think>` gain alike.
- This explains HX's +0.95 closing hazard. It does not explain why Q9, at about half the noise, is not shorter than HX.

**T1 (CPU, existing texts, minutes; no GPU).**
- Decode the token ids of the exact, HX, Q9 and 8-bit runs for the 546 Zebra items (`/data-store1/…/E-0187/out/{ex,s2,s5}`).
- Count per 1K tokens, in position bins 0–2K / 2–4K / 4–8K / 8K+, paired with the exact run per item:
  - (a) clue re-quotes: spans of ≥ 8 tokens copied from a prompt clue;
  - (b) restated assertions: a house–attribute pair already asserted earlier, matched by regex on the prompt's attribute lists;
  - (c) Lotfi's hesitation markers;
  - (d) assertions that contradict the gold grid.
- What each account predicts:
  - H: the HX and Q9 excess is in (a) and (b), grows with position, and disappears at 8 bit.
  - R: the excess is in (c), and (a)/(b) match the exact run.
  - (d) also shows whether clues are recalled wrongly (a contradiction followed by retraction).

**T2 (GPU, the decisive intervention; about 3 GPU-h, matching the size of the exact-state arm run r40–r44).**
- Run free generation with the exact state plus i.i.d. Gaussian logit noise. Match its per-position variance to HX's measured Var over the vocabulary of (z_HX − z_EX), taken from the stage-1 forced windows as a function of position.
- Use the same 634 items and seeds.
- **Result that kills H:** this arm caps at ≥ 12 % (inside HX's interval) with HX-like excess length. That would mean noise without content reproduces the damage.
- **Result that kills R:** caps within 2.5 pp of exact (7.4 %).

## 4. Idea

None yet. The ceiling is measured, but H is not supported yet. Without T1 and T2 I have no record-backed case where a new storage design chooses differently from the present code. Any design now would only re-tune the width, rounding or commit period, which are closed.

If T1 and T2 support H, the next design should change what is stored for old writes, so that it no longer goes through the per-head width floor, and score it on retrieval error of re-quoted content. If they support R, the right quantity is logit variance at high-entropy positions. A sampler-side fix would then need the user to lift the fixed sampler in `CHARTER.md:87`.

Sources:
- [Lotfi et al., Quantized Reasoning Models Think They Need to Think Longer, but They Do Not (arXiv 2606.00206)](https://arxiv.org/html/2606.00206v1)
- [Liu et al., Hold Onto That Thought: Assessing KV Cache Compression On Reasoning (arXiv 2512.12008)](https://arxiv.org/abs/2512.12008)
- [AbridgeKV (arXiv 2610.20641)](https://arxiv.org/abs/2610.20641)
- [Quantization Hurts Reasoning? (arXiv 2504.04823)](https://arxiv.org/html/2504.04823v2)


### outside
# E-0187 ideas round, outside angle: state error as a restart process

The quantity every attempt chooses is the per-head state width (plus the rounding rule), scored by a mean distortion (forced KL, Eq. 8, JSD). That quantity is closed here. What I change is the principle the cost is built on.

## 1. Evidence

**Ours**
- Failures are caps, not wrong answers: caps 7.4 / 14.5 / 17.8 % (exact / HX / Q9), finished-wrong 0.2 / 1.7 / 0.2 % (`question.md:50`).
- On the 501 items all three close, length is 4,476 / 5,590 / 5,755 tokens at accuracy 99.8 / 98.6 / 99.8 % (`question.md:50`).
- Capped outputs are not loops (`question.md:38`).
- Q9 has 2.4x lower forced KL but more caps; its error is bursty, 0.109 commits per write at 5.9x error per commit (`question.md:15`).
- Closing hazard is not suppressed (`question.md:45`).
- All heads at 8 bit removes 1,550 tokens and 5.7 pp of caps (`question.md:55`).

**Published (abstracts opened only, no full text)**
- [Lotfi et al., arXiv:2606.00206](https://arxiv.org/abs/2606.00206): aggressive weight PTQ lowers accuracy while lengthening the chain of thought. High-KL positions coincide with high-entropy positions where "wait / but / alternatively" are sampled; a logit penalty on those markers cuts length 12-23 %. The link is correlational.
- [arXiv:2612.11997](https://arxiv.org/abs/2612.11997): severe compression raises non-termination in 48 of 49 combinations. GPTQ 3-bit gives "long traces without a loop", and forcing an answer recovers a median of 20 % of the loss. Why those states arise is not explained.
- [arXiv:2605.27965](https://arxiv.org/abs/2605.27965): on Qwen3-8B AIME traces, incorrect traces show backtracks that persist and cluster late.
- Outside field, jobs that must start over after a failure: [Asmussen, Fiorini, Lipsky, Rolski, Sheahan, arXiv:0706.0403](https://arxiv.org/abs/0706.0403). Abstract: "if the task time distribution has an unbounded support then the total time distribution H is always heavy-tailed".
- The mean for a fixed task length t and failure rate β is (e^{βt} − 1)/β. I saw this only in a search excerpt of [Lipsky et al.](https://www.thiele.au.dk/fileadmin/www.thiele.au.dk/Events/2011/SA/slides/LipskyDoranGokhale.pdf), not in an opened document. The Daly checkpoint paper returned 404 and is not cited.

Nobody measures recurrent-state error against rework; the published work is all weight compression.

## 2. Gap

**Question.** Why does a codec that halves the mean read error (Q9) produce longer texts and more caps? Is the damage an average (distortion per token) or an event process (faults that force re-derivation)?

**Why it is open.** The published account (markers at high-KL positions) is a mean-shift account. It predicts Q9 ≤ HX in length, and the records contradict that (`question.md:50`). This is an observation of ours that the best published account cannot explain.

**Gain.**
- Upper bound: exact − HX = +8.7 pp accuracy [6.3, 11.2], −7.1 pp caps (`question.md:50`).
- All-8-bit recovers +6.9 pp at about twice the memory (`question.md:55`).
- Share reachable at equal bytes: unknown.
- Scorer noise: about ±2.3 pp on 634 pairs (`question.md:38`).

## 3. Hypothesis

**H, restart process.** Reasoning is a chain of segments. A segment of w tokens is a deduction that leans on bindings held in the GDN state. A read whose error crosses the recall's decision margin yields a wrong or missing fact. The attention path (the text itself) usually exposes it, and the model re-derives: the segment starts over.

With fault rate λ per token, the expected segment time is (e^{λw} − 1)/λ, not w. Three consequences:

- **Faults are detected, not silent.** Finished answers stay right (0.2 → 1.7 → 0.2 % finished-wrong) while length and caps rise.
- **Cost is convex in λw and the total time is heavy-tailed.** Long-dependency items cap without looping, and a small change in λ gives a cliff (charter: about 7 MB).
- **The damaging quantity is the exceedance rate λ, not the mean error.** Q9 lowers the mean but concentrates error into commits at 5.9x. That can raise λ while KL falls, which would explain the reversal.

As a scale only: 5,590 / 4,476 = 1.25 corresponds to λw ≈ 0.43 if exact were fault-free. It is not (7.4 % caps), so this is not a fit.

**Rival, uniform dilation (Lotfi).** Error raises hesitation at every uncertain token. No fact is wrong and nothing is rolled back; length scales by a constant factor.

**Cheapest test (CPU only, existing files).**

T0, minutes, on `experiments/E-0187/results/pu_{EE,HX,Q9,A8}_{zebra,math}.jsonl` (fields `n_gen`, `hit_cap`):
- Fit r = median n_HX / n_EE on co-closing items.
- Predict HX caps as n_EE · r > 16,384 and compare with the observed 14.5 %.
- Compare the spread and skew of log(n_HX / n_EE) with log(n_A8 / n_EE), which is the trajectory-noise control (A8 ≈ exact, `question.md:55`).
- The rival predicts caps reproduced by scaling and no extra right skew. H predicts under-prediction of caps and skew that grows with n_EE.

T1, about one day, on the Zebra texts under `/data-store1/.../E-0187/out` (`facts.md:14`):
- Parse every assertion "house i, attribute = value" per arm and label it against the gold grid and its position:
  - new-correct;
  - false;
  - re-assertion of a cell already asserted correctly more than 200 tokens earlier;
  - retraction.
- Report per 1K tokens the false-assertion rate F and the rework tokens (false assertion to its retraction, plus re-derivation spans).
- Split false assertions into "contradicts a prompt clue" (misrecalled clue) and "contradicts an earlier own deduction" (lost deduction). Re-assertions with no false statement before them are forgetting.

**H predicts**
- F_HX > F_EE and F_A8 ≈ F_EE.
- Rework tokens are at least half of HX's excess length on co-closing Zebra items.
- F_Q9 ≥ F_HX.
- Capped items show many re-assertions of correct cells.

**Kills H:** F equal across exact and HX within its CI, or rework below 25 % of the excess. Then the dilation is diffuse and the rival stands.

## 4. Idea

None yet. H is untested, so I stop at T0 and T1.

If T1 supports H, the right state quantity for a codec or width cost is the per-head rate at which read-subspace error exceeds the recall margin (events per write). Fault rates of separate sources superpose, and the item cost is (e^{λw} − 1)/λ.

- **Concrete disagreement already on record.** The mean-KL rule ranks Q9 (0.0089) above HX (0.0213) (`question.md:15`); the fault-rate rule ranks by exceedance. Free generation sides against the mean (caps 17.8 vs 14.5 %). The exceedance values are unknown.
- **Measure first.** The per-write distribution of read-subspace error for HX and Q9 can be taken from `out/rec` and `out/replay` (`question.md:27-28`), and its upper-tail mass compared with F from T1.
- **Control that would give the same gain if the cause is wrong.** The Lotfi marker penalty at decode.
- **Nearest published method by what it decides.** Lotfi et al. decide which tokens to penalise at sampling. This would decide what the state codec must keep rare, and it changes no sampling.

**Relation to `tried.md`.**
- fpt1 restated finishing as competing risks with no observable price. Here the event (false assertion and rework) is observable in the text against gold.
- G-0171's reopening condition, "a score that predicts termination", is what λ would be.
- E-0174's exit pricing targeted the closing hazard, which r38 showed is not the cause (`question.md:45`).

