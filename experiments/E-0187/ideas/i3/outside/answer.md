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
