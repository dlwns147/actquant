## Recommendation

Keep the joint queue. Replace its state-head score with one that follows the errors of the **actually stored state**. First establish how much better allocation could become even with measured damage. Test basis selection separately.

### Why the score has failed to distinguish itself

The user wants an effective, efficient way to lower state and KV precision together as generation consumes a fixed memory budget, across hybrid architectures. A gain from using available memory better is valuable, but it does not establish a better head score.

Nemotron at 4K and .50 makes this distinction clear. J incurs 19% of the damage of progressive KV with fixed GGA+PW state. Substituting GGA's head score at J's state bytes gives 102% of J's damage. Shuffling heads gives 4,170%. Head choice matters enormously, yet both scores identify much of the same structure.

The newer raw 8K records deserve attention. All six completed texts I could verify favor J over G2, including one counter with 118 versus 216 summed KL. Read the complete paired result before declaring another tie.

Three explanations compete.

- **Wrong error trajectory.** Both scores evaluate rounding near exact states. Real folds round previously rounded states. At head (5,71), measured damage falls from .041 with exact-state errors injected to .000014 with actual storage. This predicts head-specific corrections even at small perturbations.
- **Nonlinear model response.** Two heads show 8–13-fold attenuation as injected amplitude increases. This predicts errors remaining after correcting storage, concentrated among large perturbations.
- **Little room in the decisions.** Badly priced heads might already be protected by both methods. This predicts better numerical forecasts without better queues.

The first explanation best explains the forecast failure. The third remains a serious explanation for the allocation tie. Qwen's measured state cuts account for only 9.6% of total damage at 8K (r4095). Even perfect elimination there offers limited returns.

### The score

On calibration texts, record exact head inputs, transitions and read vectors. Replay each head locally at each allowed width, retaining its eight FP8 writes and folding every ninth write. At a width change, convert the existing stored matrix and preserve pending writes exactly as the engine does.

For exact recurrence \(S_t=A_tS_{t-1}+B_t\), let \(\hat S_t\) be the replayed logical state including pending writes. Compute the actual innovation

\[
e_t=\hat S_t-(A_t\hat S_{t-1}+B_t).
\]

With J's existing exact-model adjoint \(g_t\) for sampled log probabilities, price the trajectory by

\[
C=\frac{1}{2T}\mathbb E\left[\left(\sum_t\langle g_t,e_t\rangle\right)^2\right].
\]

Use independent model-sampled labels across tokens and J's eight draws. The square follows from the local Fisher approximation. Summing first retains temporal covariance. Using innovations avoids counting propagated error twice. Cache the adjoints and replay heads in parallel. Rank legal cuts by the difference between continuing and lowering, divided by actual bytes freed. Keep J's KV rule unchanged.

### One first test

Use Nemotron's 8K .50 gradual schedule, with separate calibration and eight unseen puzzle/counter texts. First finish owed 21's FP32 check, horizon comparison and partition by J's final widths.

Freeze J's KV history and state width counts at every cut. Within the existing 40 measured heads, assign complete width trajectories by minimum-cost matching. Compare J, GGA, coherent summation with exact-state errors, the proposed stored-state score, and an optimistic assignment using directly measured single-head trajectory damage. Measure every resulting queue end to end. The last arm estimates attainable improvement within these assignments, without assuming independent damage is exact.

Use paired total KL against the stronger of J and GGA. Require a ratio ≤.90 with a paired 95% upper bound below one, inheriting step 301's meaningful improvement threshold. Keep the initial measurement within three GPU-hours by using existing measurements and a timed smoke test before expanding trajectory coverage.

- If measured assignment cannot recover 10%, stop this ordering route for that panel.
- If it can and the new score passes, test unrestricted joint queues on both recurrent families.
- If only coherent summation passes, keep that simpler correction.
- If measured assignment wins and both predictions fail, test saturation on the exchanges responsible.

The gain is unknown. The .98 split-half rank agreement supports measuring the ceiling, without forecasting a queue gain.

### What should proceed alongside it

Run Nemotron ZebraLogic answers now with J, G2, progressive KV on GGA+PW and static GGA+PW. Report natural accuracy, completion and throughput separately. Packed pools still prevent an equal-measured-peak claim.

The earlier decision to require accurate absolute prices before answers has lost its reason. The actual queues already passed. Owed 20 supports transfer but rejects universal rotation. Next compare per-head basis selection against the better whole-model basis at identical widths, charging transforms and metadata. Owed 1–2 and 12–13 remain prerequisites for their respective memory claims. Owed 5 requires fresh counters. Owed 8 loses urgency after the slot-search failure. Owed 19 stays deferred.

[​​GGA+PW](https://arxiv.org/abs/2610.39931) supplies gradient allocation, [ReplaySSM](https://arxiv.org/abs/2610.13778) buffered recurrence, [LoReS](https://arxiv.org/abs/2611.01864) temporal rounding analysis and [PM-KVQ](https://arxiv.org/abs/2505.18610) progressive KV. The open question is whether pricing actual stored innovations improves dynamic decisions beyond these methods.

Requirements:

- 2026-12-27 — “아 그래서 8비트 pw를 상한으로 두고 하라 했잖아 16비트는 안좋다는 걸 너도 잘알잖아” — Start state at eight bits with PW.
- 2026-12-27 — “4에서 하면 되지 않나? 애초에 우리 kv 탐색공간은 2 3 4 이지 않나” — Retain the KV menu.
- 2026-12-28 — “PW는 모든 state quant 에 넣는게 아니냐고” — Keep PW across comparison arms.
- 2026-12-28 — “그니까 정답률에 대한 근본적인 분석을 반영해서 해결책을 제안해야지 accuracy 만 보는게 아니라 토큰 로짓 등 모든 걸 고려해서” — Derive the score from propagated errors and token probabilities. Reserve accuracy for evaluation.
- 2026-12-29 — “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — Require measured improvement over the stronger existing score.
- 2026-12-29 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Keep decisions at head level.
- 2026-12-30 — “이전 score 관련 실험들과 관련 연구들을 참고해서 근본적인 gap, solution 에 대한 프로세스 밟아봐” — Use earlier score failures, competing explanations and published work.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Separate allocation improvement from codec improvement.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require transfer across recurrent families.
- 2026-12-31 — “그니까 왜 아직도 점수에 기존 방법보다 더나은 방법을 못찾는 거지?” — Test shared forecast failure and achievable allocation improvement directly.
- 2026-12-31 — “아직도 수학 퍼즐에 4K 만 고려하나?” — Start at 8K with counters and puzzles, retaining broader long-output evaluation.