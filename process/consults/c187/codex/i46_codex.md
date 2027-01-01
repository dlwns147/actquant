## Recommendation

Test **agreement between independent reasoning paths at a common answer deadline**, a modified R. Keep the current allocation method until this passes. Neither natural-answer agreement nor J has yet earned a search implementation.

A gradient is not the last word. Directly measured KL avoids gradient approximation, but still measures fidelity to a reference distribution. The question worth testing is whether narrowing memory destroys the model’s ability to reach the same conclusion through different reasoning paths.

### What the evidence establishes

At equal measured peak, step 420 beats PM-KVQ with five-bit state by 5.53 points [2.52, 8.62] across the three tasks. Much of that comes from fitting longer generations. It establishes the value of dynamic allocation, leaving the value of our particular score unresolved.

The omitted results matter.

- Step 235 tested unseen state cuts. Entropy ranked damage at .762, reverse KL at .952 and the squared gradient price at .05. Non-gradient scores have worked on severe interventions.
- Step 383 reversed that lesson under real schedules. The published GGA+PW order gained 3.75 points despite worse KL. Step 423 reproduced the wrong ordering using each plan’s own generated text.
- Step 406 found three schedules within 0.3 points on average. Step 399 isolated a 2.68-point counter gain from delaying KV cuts, with virtually nothing from changing their order.

The best-supported explanation is that fidelity measures count harmless reasoning changes alongside consequential decision errors. The competing explanation is stronger for the current main-task comparisons than previously acknowledged. **The plans may solve equally well and differ mainly in when they finish.** Step 383 found 97.5% correct in both arms where both finished.

Step 425 cannot distinguish these explanations. Its agreement gain falls from 7.1 to 1.9 points when all four draws finish. Only 13 versus 3 disagreements support that remainder, with shared arms and a repaired parser.

### The first test

Use the saved Qwen3.5-4B W4, .50, 8K draws from steps 383 and 399d. Compare Og against Op and Of separately. These isolate state order and write frequency, respectively, and both contradict KL.

For each item take the earliest of the four natural thinking ends or memory deadlines, whichever comes first. Use the last complete 512-token checkpoint strictly before it, following the existing J proposal. Exclude items without a checkpoint after the relevant intervention and report coverage. Replay each draw’s own prefix under its actual schedule. Append the plain closing tag and generate greedily for up to 1,024 answer tokens, following step 320. Freeze the corrected post-thinking parser first.

Score each plan by the fraction of items with identical valid answers across its two draws. Report malformed answers separately and repeat on four-valid items. Never count two failures as agreement. Use paired item bootstrap intervals, resampling shared items together.

The decision-stability explanation predicts Og above both rivals in agreement **and forced correctness**. The finishing explanation predicts approximately zero differences. Confidently repeating an error raises agreement without improving correctness. Reveal labels only after locking the score. Forced correctness is a diagnostic, never the final benchmark.

Advance only if both agreement differences are positive, their equally weighted mean has a positive 95% lower bound, and pooled forced correctness also has a positive lower bound. A significant reversal kills the score. Otherwise add the saved 16K observations where available once, then park unresolved results. Cap the initial replay at three GPU-hours. Report incomplete coverage if necessary.

### How it would select cuts

On independent unlabeled calibration items, compare legal next cuts from the same already-compressed prefix, continuing each with the incumbent queue to a common deadline. For two independent continuations, expected agreement is \(C=\sum_a p(a)^2\). Price a cut by the reduction in \(C\) divided by actual bytes freed. Choose the smallest loss per byte. Start with competing state and KV cuts where the incumbent and published orders disagree. Measure calibration cost before expanding. J risks rewarding confident commitment to a wrong answer and requires a choice of distractors.

**M = 3 accuracy points. U is unknown.** Step 422’s W4 advantage of 1.78 [−1.17, 4.72] cannot bound another allocation. Before building the queue, compute the paired itemwise oracle over available equal-cap schedules against Og and the simple published-order rival, averaging seeds before maximizing and weighting tasks equally. An upper bound below three ends selection among those schedules alone.

### What waits

Owed 93 precedes any new allocation verdict. Owed 25 becomes relevant again if the screen passes. Owed 97 limits claims about KL itself. Owed 96 applies before claiming regeneration as novel. Owed 98 has returned no qualifying state repair. The other outstanding engineering and baseline checks do not block this diagnostic.

The earlier decision to pursue one-bit V addressed the wrong problem. Keep the width menu unchanged. Step 418 supports repeated matrix rounding as a source of distortion, but supplies no new state codec that improves answers.

[Self-consistency](https://arxiv.org/abs/2203.11171) and [Answer Convergence](https://arxiv.org/abs/2506.02536) already use agreement for decoding and stopping. Neither supplies this joint marginal allocation rule. [PM-KVQ](https://arxiv.org/abs/2505.18610) is already compared. Its sensitivity order combined with GGA+PW and on-demand cuts remains the essential simpler rival. No novelty or accuracy gain is established yet.

Requirements:
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Joint cuts preserve the fixed memory constraint.
- 2026-12-26 — “글고 강제로 끊어서 채점하는게 올바른 비교용인가?” — Forced answers diagnose the mechanism only.
- 2026-12-28 — “정답률을 직접 사용하는방법이잖아” — Labels never enter the allocation score.
- 2026-12-29 — “망각이 일반적으로 효과가 있으면 고려해도 되지 그게 이번태스크에만 들어맞는 역할이면 크게 의미가 없고” — Finishing alone earns no allocation claim.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — The proposal targets the first contribution and reports the second as unresolved.
- 2027-01-02 — “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — No expansion of widths or tasks.
- 2027-01-02 — “내가 말한 기여에서 진행이 잇지 않는 이상 진행이 없는 거나 마찬가지임” — Existing baseline gains are distinguished from a new method.
- 2027-01-02 — “score 는 gradient 기반이 끝임? 다른거 해볼 여지가 없느거임” — Earlier non-gradient evidence and an untested alternative are identified.
- 2027-01-02 — “KL 기반이면 결국 gradient 로 근사하는 방향아닌가? 아예 다른 방향은 잘 안되나?” — The proposed objective uses independent answer agreement without reference logits.