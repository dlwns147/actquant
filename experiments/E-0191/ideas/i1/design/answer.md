# E-0191: why the fixed-text tests miss W5S, and the measurement that would settle it

The h-vs-r question is already mostly answered. The open problem is why every measurement on fixed text misses W5S. I stop at one cheap measurement and propose no idea yet.

**The quantity closed to this angle.** Every incumbent and every failed attempt chooses a width for each head. It prices that width in one of two ways: by how the plan reads a *fixed* text (Eq. 8, KL/JSD, output error, cue odds, `facts.md:21`), or by one whole-plan exit rate (HX1017, `tried.md:34`). What I change is where the cost information comes from: whose text is read, and by which model.

## 1. Evidence

- **W5S beats HX1017 on every fixed-text measure but finishes worse.**

  | | forced KL | cue shift | `</think>` shift | entropy shift | unfinished |
  |---|---|---|---|---|---|
  | W5S | 0.028 | −0.002 | +0.42 | +0.005 | 69.2 % |
  | HX1017 | 0.040 | −0.25 | +0.50 | +0.004 | 53.0 % |

  Sources: `results/step2c.json` lines 98–121 and 2–25; `facts.md:7,11`. On a fixed text W5S would close about as readily as HX1017. Its own free text shows nothing odd: 8-gram repeats 0.29 vs 0.28, no loops, cues 6.2 vs 6.3 per 1,000 (`facts.md:18`).
- **For DB7 the loss is in what gets written.** The written tokens (r) carry 12.2 [8.8, 15.9] of the 13.5-point closing gap; the closing probability (h) carries 1.2 (`facts.md:14`). r_H reaches a first place where either plan could close on 214 of 400 paths, r_D on 163. Cue mass explains only 4.0 of 11.2 (`facts.md:15`).
- **The effect is signed and comes from error renewed at each write, not from stored history.** `results/step2b.json`: DB7 cue "later" +0.28/+0.29/+0.22 per window, "history" about 0.0. HX1017 cue odd part −0.22, even part +0.02 (`results/step2.json` lines 71–78).
- **Finished answers are right 96–100 % of the time, and the right answer is first written at about 700–800 tokens in every plan** (`facts.md:19`). The loss is in failing to finish, not in being wrong.
- **Literature.**
  - [2606.00206](https://arxiv.org/abs/2606.00206) (weights/KV, AWQ/GPTQ/FlatQuant) traces overthinking to high-KL positions where models sample "wait / but / alternatively", and penalizes those markers. That account predicts W5S is harmless: zero cue shift, lowest KL. It is not harmless.
  - [2612.11997](https://arxiv.org/abs/2612.11997) (84 compressed model × task pairs): compression does not make repetition more self-reinforcing; "compressed models start loops from states that the dense model leaves". Forcing an answer recovers only about 20 % of the lost accuracy. Both point to the paths taken, not to one-step readouts.
  - Neither paper measures a teacher-forced vs free-generation split for state error; I found none that does.

## 2. Question, then problem

h vs r is answered for DB7 (r about 90 %), and the sign question is answered (renewed signed error that reverses with sign). Neither answer separates W5S from HX1017, so neither changes a width decision.

**A better question for G-80:** does W5S fail because its *own text* drifts into regions where even the exact model would not close (text drift)? Or because the plan reads *its own contexts* differently from fixed ones (context-conditional reading)?

What the project would do under each answer:

- **Text drift:** every open-loop cost is blind to the failure by construction. The cost model would have to be built from the plan's own generations, read by the exact model.
- **Context-conditional reading:** forced replay on the plan's own text, read by the plan, is enough. That fits the existing replay tool (about 5 min per 128 rows × 4,096 tokens, `facts.md:22`) and needs no free runs per candidate.

**Problem.** The best benchmark-free costs (HG7 at 85.5, W5S at 80.3) trail the plan kept after accuracy runs (HX1017 at 89.6) by 4.1–9.3 points on 634 items, and exact reaches 92.4 (`facts.md:7–11`). The upper bound in goal units is about 4–7 points. The paired CI on 634 items is not in my files, so the noise of that scorer is unknown here.

**Cheapest measurement that settles it** (a 2 × 2 of text source × reader):

- **Texts:** the saved free generations in E-0190 `out/d/{RSR, HG7, DBR, W5S, EE}_{0,1}.jsonl` (named in `code/free191.py:10–12`), math kind, 128 prompts each, thinking tokens 1,024–5,120.
- **Readers:** forced replay with the exact state, and with the text's own plan state (W4, KV 3 bit, RSR).
- **Readout:** pooled h = expected closes per 1,000 tokens, as defined in `code/pre191.py:1`. Cue and neutral log-odds alongside.
- **Cost:** about 10 cells × 5 min, roughly 1 GPU-h. No new generation.
- **Statistic:** R(reader, own text of P) − R(reader, own text of HX1017), bootstrapped over prompts. Rank-correlate it with the unfinished rates of the five plans.

## 3. Hypothesis

**Mine: closed-loop text drift.** The renewed signed write error shifts each token choice slightly (KL 0.02–0.04 per token). Because the text feeds back into the state, the path settles where closing is unlikely, even for a clean reader. This is the mechanism `facts.md:14` shows for DB7. What W5S drifts toward is not the cue words.

- **Prediction:** with the exact model reading each plan's own text, the readiness for W5S (and DB7) is below that for HX1017, beyond its CI. The fixed-text CI half-width was about 0.2 on 32 texts, so roughly 0.1 on 128. The order over the five plans should follow their unfinished rates (HX1017 < HG7 < DB7 ≈ W5E ≈ W5S).
- **Kills it:** the exact-reader gap on W5S text is within ±0.1 of HX1017's.

**Rival: context-conditional reading.** The deficit appears only in the cell where W5S reads its own text, with no exact-reader gap.

**If neither cell orders W5S below HX1017,** both explanations are dead. The loss would then lie past 5K tokens or in something closing readiness does not see, and the next step is the same 2 × 2 at the 8–12K window.

## 4. Idea

None yet. My hypothesis is not supported and the gain from an answer is unmeasured, so by the brief I stop at the measurement above.

What would follow, so the measurement is not an end in itself:

- **If text drift holds:** the assumption every incumbent shares (score a width by how the plan reads a fixed text) is false in principle. The design change is to take the cost from short forks that start at the first written answer (about 800 tokens) and are judged by the exact model's closing readiness.
  - Its weak side is known: the performance-difference derivations vsp1/fpt1 found direct estimators of this kind too noisy for a DP (`tried.md:24–25`). It has to be built against that bound, not around it.
- **If the rival holds:** a per-head signed cost from forced replay on the incumbent's own text. Signed costs can cancel, which matters because layers push against each other (`facts.md:16`).

Concrete case for either: on fixed text, the existing measures rank W5S ≥ HX1017 (KL 0.028 vs 0.040, close +0.42 vs +0.50), while the truth is 69.2 % vs 53.0 % unfinished. Any design is retired if it does not reverse that order.

Sources:
- [arXiv 2606.00206 — Quantized Reasoning Models Think They Need to Think Longer, but They Do Not](https://arxiv.org/abs/2606.00206)
- [arXiv 2612.11997 — How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination](https://arxiv.org/abs/2612.11997)
- [RTAQ, arXiv 2611.37751](https://arxiv.org/pdf/2611.37751)
