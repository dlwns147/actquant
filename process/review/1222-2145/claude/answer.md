# Research review 1222-2145

## Recommendation

**Continue the current course: score step 6b as soon as r53/r54 land. Then split whichever channel it names by the *kind* of error, using the same boundary-swap harness, not by head group and not by a new codec.**

Step 6b is the right experiment. It turns "state error lengthens Zebra reasoning after the grid is right" into a fixed-text intervention with a free-generation outcome. Four arms on 80 items took about 23 minutes of wall time on four GPUs (`E-0187/jobs.jsonl`, s6main_0 wall 1,382 s). That makes it the fastest causal assay in the project whose outcome is free generation, so the next step should reuse it.

### The next step after 6b

6b says *where in time* the damaging error sits: later writes, the stored GDN state, or KV history. It does not say *what property* of the error does the damage, and that property is what a width cost must price. Three results now show that summed squared read error on a short forced window is the wrong property:

- **Q9 paradox.** Q9 cuts forced KL 2.4x, yet reasons no shorter and caps more: 17.8 % against 14.5 % for HX (r32, r44).
- **Errors are not independent.** Successive write errors add up coherently: accumulated over independent is 1.71 under the 3-bit codec and 5.49 under RTN 8 bit (E-0186 r67). The causal arm V shrinks each write's error by 29 % yet enlarges the accumulated error by 46 % and harms KL.
- **The damage is late.** HX minus exact after the solved point is +46 tokens within 2,048, +319 within 4,096 and +871 within 8,192 (`step6b.md:29-30`).

The second result also undercuts the earlier finding that a recall cost reduces to weighted readout MSE. That reduction was derived "under independent additive error" (`ideas/i1/decision/tried.md:30`, irl1), and r67 shows the premise fails.

**Hypothesis to test.** The damaging part is the signal-correlated part of the error: stored content attenuated or lost, especially old or weak content such as "this was checked". The zero-mean noise part dominates short-window KL but does not cause the lengthening. This would explain why Q9 reaches the grid sooner (+345 against +588 tokens) and then spends more after it (+1,506 against +1,043; `step6a_text.md` items 3 and 5). It is not established.

**The test, if 6b names GDN.** At the boundary both states exist on identical tokens, so D = S_HX − S_EX is known exactly. Add partial-swap arms with exact updates after:

- **SW-g (gain only):** S_EX scaled by the per-head least-squares gain of S_HX on S_EX.
- **SW-n (noise only):** S_EX plus the residual of that fit.
- **Readout:** the same R, tokens from the boundary to `</think>`, with the same items and seeds.

The outcome is a named error property rather than a location. If gain reproduces ST − SW, the per-head cost is the retention loss by write age. That can be measured on calibration traces by probing the state with the keys of old writes.

**If 6b names WRITES.** Run the same split on post-boundary writes: exact writes plus gain-only error, against exact writes plus matched-energy random error.

**If 6b names KV.** A state-only cost at the solved point cannot work. The cost must then be measured on what the state error leaves in the residual stream earlier in the text, so return to the first roughly 2,000 tokens, as `step6b.md` already says.

### Risk to manage now: 6b may not name any channel

The historical effect of +871 [655, 1,091] on 477 pairs implies a per-pair standard deviation near 2,400 tokens. With 80 items and 3 seeds, I estimate a CI half-width of 300 to 530 tokens. TOTAL should clear zero, but a component under about 400 tokens will not be named.

If the split comes back unresolved, extend the same design to more of the 490 eligible items (about 2.5 GPU-h per 80) before interpreting. Do not read shares off a non-significant split.

### Zero-GPU side action before E-0189 scores

E-0189 adds six plans with free-generation caps on the same 634 items. With EE, HX, Q9 and A8 that makes ten arms. This is the first panel on which a cross-head currency can be checked against free-generation accuracy rather than forced KL.

Before the scores land, freeze the predicted arm ordering for every currency on hand:

- **Eq. 8:** already frozen in `E-0189/plan.md:16`.
- **p69.**
- **The r30 replay-table read-error sum.**

The cost is CPU minutes. It turns a control run into a prospective currency test. Without it, the comparison will be post hoc again.

## Comparison with the alternatives

- **P2 / PW head-group arms (held).** They would be informative because A8 was STRONG, and Codex's read a3 recommended them. But they answer "which heads" at unequal bytes, and the user ruled them out on 12-22 (`goal_sources.md:153`). The kind-of-error split costs about the same and yields something a cost can be built from. Keep them held.
- **Logit-noise arm (Opus T2; set aside).** It tests content-free noise at the output. The state-level gain/noise split tests the same rival closer to the codec, and the Q9 result already weakens a pure noise account. Keep it second.
- **Outside the project.** Lotfi et al. (arXiv 2606.00206) report the same symptom under weight quantization: longer reasoning, with the right answer reached but not committed. I opened only the abstract page. It reports a strong correlation between KL and entropy, plus a sampler-side penalty on hesitation markers. The project's records speak against that account here: markers are only +0.2 per 1K tokens [-0.1, 0.4] (`step6a_text.md` item 6). A sampler fix is outside the charter. I found no published account for recurrent-state error, so the mechanism would be a distinct claim if 6b and the split hold.

## Progress

**Last six hours (about 16:50 to 21:45): the most productive window of the three days.** The idle period from 06:10 ended at 16:53, and each result since has changed the picture.

| Run | Result |
|---|---|
| r32 | Q9 INCONCLUSIVE, leaning loss: −1.7 pp [−4.1, +0.6]. Every Q9 loss is a cap. |
| r35, r38 | Closing probability is not the main cause. HX closes more readily than exact; Q9 suppresses genuine closes somewhat. That explains at most about a third of Q9's lost items (10.3 of 33). |
| r44 | Exact state on the same 634 items: 92.4 % against HX 83.8 % and Q9 82.0 %. Caps 7.4 / 14.5 / 17.8 %. This is the project's first measured ceiling: 8.7 pp, almost all caps. |
| r49 | All heads at 8 bit: 90.7 %, caps 8.8 %. State error is the cause, not the kernel or sampler. |
| Step 6a | On Zebra, about two thirds of the excess length comes after the grid is already right. It is repetition of correct cells, not false statements. MATH shows no mean length gap. |
| E-0186 r57–r67 | The read-subspace mechanism holds on 9B models and under the deployed-style codec. Write errors accumulate coherently. |
| E-0188 r13, r14 | Bounded QERA fails. A funded sidecar loses to HX because the donor damage exceeds the correction. |
| E-0189 | 3-bit GGA+PW control launched at the user's request. |

**What the last chosen direction established.**

- **Established:** forced-window KL does not predict free-generation failure. The gap to exact is termination through longer reasoning.
- **Left open:**
  - Why Q9 is worse after the grid.
  - Whether the cap excess on MATH has the same mechanism. The mean length there is equal, n = 88, and there is no gold-step analysis.
  - The local/inherited decomposition on the 16 recorded histories, last review's D2 and the stated secondary. I found no record that it ran.
- **Never tested:** any equal-byte allocation or codec against the new ceiling.

**Over three days.** The project moved from "no own price survives" (E-0182, E-0183, E-0185 r40) to knowing why. Every price was calibrated on a quantity (short forced-window error on correct text) that the Q9 result shows is decoupled from the failure. That is real progress toward G-80, although no own cost model exists yet.

## Root cause of what holds the work back

The weak link is neither ideas nor speed in this window. It is the missing validated intermediate measure between state error and free-generation outcome. Until one exists, each candidate cost can only be judged by a full 634-item run, and each proxy can mislead as forced KL did.

Step 6b's readout is the first candidate for such a measure. That is why I recommend building the next two steps on it rather than branching.

A second, operational cause is the ten-hour gap from 06:10 to 16:53 with finished outputs unread. It did not recur in this window.

## Uncertainties

- I could not read any result file on `/data-store1` or gs14. All numbers are from logs and plan files.
- r53 and r54 had no end record when I read `jobs.jsonl`, so 6b is unscored.
- The power estimate for 6b is mine. It assumes the 477-pair historical spread carries over.
- The gain/noise split is not an exact decomposition, since the two parts may interact. Report the sum against ST − SW.
- The Zebra mechanism may not hold for MATH, which carries the larger per-task gap to exact (70.5 against 83.0).
- By my tally E-0187 is near its 40 GPU-h budget. The follow-up arms need a raise of about 3 GPU-h.

Sources:
- [Lotfi et al., Quantized Reasoning Models Think They Need to Think Longer, but They Do Not (arXiv 2606.00206)](https://arxiv.org/abs/2606.00206)

```review
direction: {next: "Score step 6b when r53/r54 land; then, in the same boundary-swap harness, split the named channel by kind of error (GDN named: boundary arms SW-g = exact state with per-head fitted gain only, SW-n = exact state plus the residual of that fit; WRITES named: the same gain-only vs matched-energy-noise split on post-boundary writes; KV named: go to the first ~2,000 tokens). Keep P2/PW held. Before E-0189 scores, freeze each available currency's predicted ordering of its arms (Eq. 8, p69, r30 table sum).", why: "6b locates the damaging error in time but a width cost needs the property of the error that causes lengthening; squared short-window read error is shown to be the wrong property (Q9: KL 2.4x lower, caps higher; write errors add coherently; damage appears >2,048 tokens after the solved point). The 6b harness gives a free-generation causal answer in ~25 min wall, so the next step should reuse it instead of full 634-item arms or head-group swaps.", evidence: "E-0187/log.md r32 (Q9 -1.7 [-4.1,+0.6], all losses caps), r44 (EE 92.4 / HX 83.8 / Q9 82.0; caps 7.4/14.5/17.8), r49 (A8 90.7, caps 8.8), step6a_text.md items 3,5 (HX +588 before / +1,043 after grid; Q9 +345 / +1,506), step6b.md:29-30 (+46 within 2,048, +871 within 8,192), jobs.jsonl s6main_0 wall 1,382 s; E-0186/log.md r67 (accumulated/independent 1.71 and 5.49; V -29 % per write, +46 % accumulated); ideas/i1/decision/tried.md:30 (recall cost = readout MSE only under independent additive error); goal_sources.md:153", test: "On the 6b items and seeds, R = tokens from boundary to </think> (cap 8,192): does the gain-only arm reproduce the named component (CI lo > 0 and >= half of it) while the noise-only arm stays inside the +-290 equivalence margin, or the reverse?", cost: "6b scoring: CPU minutes; split arms ~2.5 GPU-h per 4 arms x 80 items (needs ~3 GPU-h budget raise on E-0187); currency forecasts: CPU minutes", decide: "if gain-only reproduces the component then the per-head cost is retention loss by write age, measured by old-key probes on calibration traces, and the first own equal-byte plan is built on it; if noise-only reproduces it then accumulated coherent read noise is the target and the logit-noise arm is redundant; if neither or both, the error acts through interaction and the next test is the logit-noise arm (Opus T2). If 6b itself names no component, extend 6b to more of the 490 eligible items before any split."}
blockers: []
```
