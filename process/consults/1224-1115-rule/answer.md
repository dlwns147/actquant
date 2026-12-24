## 1. Why HX1017 beats DB7

**Yes, for most of this particular gap. No, for optimality.**

Keeping DB7’s bytes and widths fixed, copying HX1017’s forgetting in just 22 heads recovers 10.2 of 13.5 points in closing and 9.1 of 7.8 points in accuracy. Moving the same losses to matched heads gains nothing. This establishes a causal, head-specific mechanism. The remaining accuracy difference from HX1017 is statistically unresolved.

It establishes sufficiency for most of the gain. Necessity remains open. The clean reverse experiment is HX1017 with those 22 heads’ excess forgetting removed, preserving writes. Step 23 tests a different intervention since S77 overlaps the 22 in only one head.

Explaining why HX1017 wins across plans still requires predicting which heads benefit from forgetting and which need accurate writes. E gets the HX1017–C9 comparison backwards. Step 22 can locate that failure.

The engineering implication is to **control forgetting explicitly and spend bits on preserving writes.** HX1017 may be an accidental implementation of a useful intervention.

## 2. Freeze one decisive test

Choose **the 77 highest signed E scores from the 48 random texts, with 5% loss of old content per write, on exact state.** Leave new writes untouched. Freeze the list before seeing further results.

Use two arms, requiring only one new run if existing samples match.

- **E77** — the proposed rule.
- **S77** — the [slowest 10% rule](https://arxiv.org/abs/2612.29580), at identical loss.

Matching head count and dose isolates selection. Exact state removes weak-write confounding. S77 already achieves 61.2% closed and 33.1% right. [Global faster decay](https://arxiv.org/abs/2611.40077) need not be a third arm for this question.

Require a positive lower bound on the paired 95% prompt-bootstrap interval for **right answers**, with closing also improving. Otherwise the superiority claim fails. An inconclusive interval does not establish equivalence. No retrospective changes to head count or score.

## 3. Cheapest transfer check

Run 50–100 fixed ZebraLogic problems, one shared seed, exact versus E77, with a generous common token cap. Reuse exact outputs if available. Report paired accuracy, tokens, budget hits and finished wrong answers.

Shorter outputs accompanied by more finished mistakes are the warning sign. If few baseline runs hit the cap, this cheaply tests whether the intervention sacrifices reasoning quality where earlier stopping offers little benefit.