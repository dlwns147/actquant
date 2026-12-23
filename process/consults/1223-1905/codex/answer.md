## A. What would count as a root cause?

I would **start at the unfinished answer and work backwards**. The missing object is the information that would have changed the continuation, at the moment it mattered.

The causal chain is:

**Width → write distortion → information retained or lost → subsequent read → choice of reasoning step → future probability of finishing.**

- **Established:** Width changes retention and update acceptance. Renewed distortion produces systematic signed effects. Gain alone reproduces substantial differences, including a causal localisation for HX1017 versus W5S.
- **Established:** Most of the closing gap travels through ordinary text generation. Even the exact reader finds W5S’s resulting text difficult to finish.
- **Missing:** Which earlier information changes which subsequent decision, whether that decision causes the finishing deficit, and whether the same explanation predicts unseen allocations.

My leading hypothesis is **incorrect persistence of reasoning commitments**. A model must retain established results while retiring superseded alternatives and completed checks. Excess persistence could reopen a settled question explicitly (DB7) or sustain unnecessary derivations without re-check vocabulary (W5S). HX1017 might benefit from forgetting. The strongest rival is loss of useful new information. W5E makes a simple update-loss explanation doubtful.

I would not assume either hypothesis during discovery.

## B. Search backwards from the outcome

### 1. Locate consequential text decisions

For each weaker plan \(P\), generate its ordinary trajectories. Define

\[
V(t)=\Pr(\text{finish by 16384}\mid
P\text{ text through }t,\ \text{HX1017 thereafter}).
\]

Maintain HX1017 alongside \(P\), reading identical tokens. At each checkpoint branch from HX1017’s own state. Completed trajectories remain completed.

**The expected increments telescope exactly to the deployed finishing gap.** This gives a quantitative accounting of where the disadvantage enters the text, without choosing cues, errors or semantic categories beforehand.

Use 192 off-benchmark prompts per comparison (DB7 and W5S), checkpoints every 256 tokens, eight continuations per checkpoint. Couple adjacent continuations with shared random numbers. Approximately 179 GPU-hours for suffixes at the stated throughput, plus replay and overhead.

Split continuations into discovery and confirmation halves. Rank negative increments within trajectories using discovery samples. Estimate their cumulative contribution independently using confirmation samples, including positive offsets. Bootstrap by prompt.

- A few windows reproducibly carrying most of the gap support decisive moments.
- Distributed confirmed increments support drift.
- Unstable rankings mean insufficient resolution, not evidence for drift.

Refine 128 selected windows at sentence boundaries, with 16 fresh continuations at eight boundaries each (~15 GPU-hours). Repeat a subset with the exact reader and reverse the plan ordering to expose dependence on the continuation policy.

### 2. Discover what changed

At consequential prefixes, sample alternative next sentences from both plans. Blindly compare continuations with high and low subsequent finishing probability. Have readers identify the earlier textual evidence distinguishing them, without seeing plan identity. Include matched inconsequential windows.

Examples might be a discarded branch, a verified equality, or an unresolved obligation. Develop the taxonomy on half the prompts and freeze it.

Force each alternative sentence after the identical prefix, rebuild the same reader, then release generation. This establishes the sentence’s downstream effect. Its differential sampling probability establishes whether the plan actually causes that choice.

### 3. Trace the information into the state

On identical text, propagate individual earlier writes through subsequent recorded transition matrices. Group contributions by the identified source spans. At the consequential decision, measure their contributions to \(q^\top S\).

**The separating intervention:** independently restore the representation of the latest relevant result and remove the surviving representation of its superseded predecessor. Use a factorial design, matched unrelated spans, equal-norm controls and reciprocal injections into HX1017. Keep KV and convolution history fixed.

Measure both the next semantic decision and eventual finishing. Rescue by removing stale content supports persistence. Rescue by restoring recent content supports failed updating. Both or neither are informative. Frozen-transition attribution alone cannot establish causality.

Budget 256 sites × six conditions × 32 continuations, approximately 45 GPU-hours at an 8k average suffix. Reserve substantial budget for held-out replication, W5E and interaction tests.

## C. Biggest danger and pilot

A sampled trajectory contains large accidental changes in finishing probability even under identical plans. Selecting the largest drops can manufacture decisive moments.

At 12,288 tokens, take 128 cached prefixes, compare two adjacent checkpoints with six paired continuations each, including a same-plan sham on half. Cost ≤0.70 GPU-hours for suffixes. Check split-half reproducibility and sham-adjusted signal. If negligible, abandon individual-window ranking and pool randomized windows by independently defined text events before localisation.

## D. Closest work

- [Thought Anchors: Which LLM Reasoning Steps Matter?](https://arxiv.org/abs/2506.19143) — sentence counterfactuals and downstream dependencies.
- [Locating and Editing Factual Associations in Mamba](https://arxiv.org/abs/2404.03646) — causal tracing and recurrent information flow.
- [Cannot Forget, Cannot Stop](https://arxiv.org/abs/2612.29580) — reproducing and reversing stalled recurrent updates.

The proposed novelty is connecting a telescoping deployment-gap decomposition to **specific source-to-decision memory failures** and then to bit allocation.

## E. Turn discovery into a width cost

On fresh unlabelled prompts, identify the validated source–decision relationships. Replay candidate widths and measure signed distortion of the relevant read contributions. Weight each by its experimentally estimated causal effect on the semantic decision and that decision’s effect on continuation success. Retain demonstrated cross-head interactions. Optimize under the byte constraint.

Freeze the rule before testing unseen allocations. Require it to predict W5E, deliberately constructed counterexamples, and both task families. Finishing alone cannot establish reasoning quality, so reserve correctness for final evaluation.