## Evidence

At half the original memory, the joint allocation method scores 56.7%, versus 62.7% for W4 alone and 49.3% for PM-KVQ with five-bit state. Only 1.78 points of the six-point deficit fall within the method’s maximum generation length, with a 95% interval of −1.17 to +4.72. Every permitted schedule reaches the same minimum widths. A better ordering cannot extend that limit (`facts.md:2–8`).

The strongest evidence for a decision worth changing comes from the state write schedule.

- Coding once every nine writes (W9) improves counter accuracy by 3.5 lines over coding every write (W1), yet loses 7.0 accuracy points on 8K maths and puzzles (`facts.md:7`).
- Applying W9 to 98 previously identified heads instead of 98 controls loses 3.75 [2.21, 5.37] correct counter lines across two draws. The loss persists on lines both arms produced (`question.md:753–754`).
- A subsequent correction establishes that the groups matched only on layer. Median memory half-lives were 33 versus 21 tokens, and their width histories differed (`question.md:756`).
- Protecting those 98 heads while applying W9 elsewhere loses 7.88 [4.50, 11.25] accuracy points against W1 on maths and puzzles (`question.md:755`).

Published results make width exposure a serious alternative explanation. [PACE, §7.1 and Figure 4](https://arxiv.org/pdf/2610.29545) finds that rounding every eight tokens beats per-token rounding below eight bits on four backbones, with greater per-token damage as precision falls. Its generation tests disable thinking and cap MATH-500 at 1,024 tokens (§6). The project’s W9 comparison therefore extends beyond the published setting.

[GGA+PW, Table 3](https://arxiv.org/pdf/2610.39931) reports 69.83% versus 63.67% for STEP+PW on Qwen3.5-4B at nominal four-bit state. This establishes the importance of allocation under a common write schedule. It leaves open whether changing the write schedule reverses the preferred allocation.

[Right On Q, Figure 1 and Appendix A](https://arxiv.org/pdf/2610.29378) shows that fixed-response training struggles particularly on long MATH-500 responses from Qwen3-1.7B W2. Its remedy uses self-generated trajectories. Here, the corresponding repetition explanation already failed. Failed-and-repeating responses were 15.0% for the method versus 16.5% for exact state (`question.md:758`). OnQ supports evaluating generated trajectories but supplies no validated criterion for this choice.

## Question and problem

Replace the original question about which heads should forget (`question.md:3`) with this one.

**Does a head’s preferred write schedule follow its computational role or the precision history assigned to it?**

If preference follows the head, a search criterion needs information about what that head preserves. If it follows precision history, the allocator should evaluate a write schedule conditional on the widths the head will receive. If neither effect survives control, retire the proposed head distinction.

The practical gap is that the current allocation criterion cannot establish which of those decisions is justified. The earlier fixed-text exchange score ranked cheap state cuts against KV 4→3 correctly only 39% of the time, versus 86% for putting state last (`question.md:282`). Even the direction of the error depends on the competing cut.

The measured counter contrast is large enough to investigate. **The attainable gain over the strongest practical method remains unknown.** In particular, W9 everywhere already scored 50.7 against 51.1 for the random-head control and 49.9 for the selected control group on the first draw (`question.md:753`). The 3.75-line contrast cannot be claimed as recoverable gain over W9.

## Hypothesis

The apparent preference of particular heads for W1 arises principally from their assigned width histories. Repeated rounding becomes more damaging as width falls. Consequently, the benefit of avoiding repeated rounding should travel with the width history when two heads exchange histories.

The strongest rival is that particular heads need recent writes available in their original representation. Their W1 preference should stay with them after the exchange. The earlier read-timing test did not establish this across both text sets (`question.md:756`).

### Cheapest discriminating measurement

Use the existing step 445 Qwen counter setup at .60, with 100 texts and two draws. Treat the existing groups solely as diagnostic interventions, as required by `facts.md:2`.

1. Within each layer, pair the 98 heads with their recorded controls by minimum total absolute difference in log half-life. Break ties by head index. Freeze the matching before generation.
2. Retain the two recorded arms. In one, only the identified heads use W9. In the other, only their controls use W9.
3. Generate two corresponding arms after exchanging each pair’s entire width history, including every transition token. Preserve KV cuts, all other heads, fold phase, seeds, slots and deadline. Verify identical packed bytes at every transition.
4. Calculate the identified-minus-control accuracy difference before and after exchange. Bootstrap paired texts, retaining both draws together. Report correct lines out of 100, correct lines both arms attempted, and first loss of the counter program using step 429’s definition (`question.md:739`).

The original difference is −3.75. The pure width-history hypothesis predicts reversal toward +3.75. The pure head-role hypothesis predicts persistence near −3.75. A negative upper confidence limit after exchange kills the predicted reversal. A positive lower limit rejects persistence. An interval spanning zero leaves the cause unresolved.

The existing contrast has approximately 1.6 lines of confidence-interval half-width. The two pure predictions differ by 7.5 lines, making this a substantially more discriminating comparison than another selected-versus-random trial. Four new counter draws cost approximately 1.6 GPU-hours (`facts.md:13`), assuming the recorded arms pass the matching checks. There is no additional deployment storage or computation.

## Decision

Use **M = 1.9 correct counter lines** for the diagnostic, following the existing threshold (`question.md:750`), and **three accuracy points** for the subsequent long-output decision (`question.md:737,755`). **U is unknown** for both improvements over the strongest practical control.

Do not build a new score yet. The previous split demonstrably loses on the target tasks, and the simplest control already captures the measured counter benefit. The exchange is the missing causal test. Only a surviving effect that subsequently improves held-out content over the better uniform schedule would justify deriving a new allocation criterion.