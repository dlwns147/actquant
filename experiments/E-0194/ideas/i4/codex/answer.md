## 1. What loss generalizes?

**Loss of the ability to resume an earlier computation after intervening work.** This is a hypothesis about content, with evidence for its physical cause but no evidence yet for its consequence on these tasks.

For a Gated DeltaNet head, using column keys,

\[
S_t=A_tM_{t-1}+B_t,\quad
A_t=\alpha_t(I-\beta_t k_tk_t^\top),\quad
B_t=\beta_t k_tv_t^\top.
\]

Let \(e_t=M_t-S_t\) denote the effective storage error, including PW accounting. Holding activations fixed, the deviation from exact recurrence satisfies

\[
\delta_t=A_t\delta_{t-1}+e_t,\qquad
\Delta r_t=q_t^\top\delta_t.
\]

A cut changes both the inherited error and every subsequent write. Even a small systematic error can survive along directions that intervening keys scarcely erase. Equal attenuation of erase and insertion can preserve equilibrium while changing how quickly a head incorporates a new fact.

For attention, with \(p=\operatorname{softmax}(Kq/\sqrt d)\), the exact read error is

\[
\Delta r=(p'-p)^\top V+p'^\top\Delta V,\quad
p'=\operatorname{softmax}((K+\Delta K)q/\sqrt d).
\]

Keys can select the wrong earlier branch. Values can corrupt the retrieved branch. A cached error can be read repeatedly, although reading it never itself requantizes that entry.

Three explanations compete.

- **Accumulated state error** predicts increasingly incorrect resumptions with intervening writes, including on identical prefixes.
- **KV retrieval error** predicts immediate failures when the next operation requires a particular earlier record.
- **Generated-token feedback** predicts much smaller effects on identical prefixes than on natural continuations.

The first has the strongest physical evidence. State retains 80% of measured damage, KV 1%, and 162 heads account for 95% of two-bit-stretch KL. These measurements establish neither content loss nor the optimal allocation. The reversal between puzzles and mathematics rules out assuming a universal ranking.

## 2. A task that can distinguish them

[LongProc, Table 2](https://arxiv.org/pdf/2501.05414) reports the following mean input/output lengths in Llama-3 tokens. The [released data](https://huggingface.co/datasets/PrincetonPLI/LongProc/blob/main/README.md) carry Apache-2.0.

| 8K configuration | Input | Output | Diagnosis |
|---|---:|---:|---|
| Countdown | 5.6K | 6.5K | Resume arithmetic search |
| Travel Planning | 6.0K | 5.3K | Restore itinerary and constraints |
| ToM Tracking | 4.1K | 7.9K | Update beliefs |
| Path Traversal | 12K | 5.8K | Long input, exclude |

None qualifies unchanged. Countdown and Travel Planning officially judge final solutions, and the paper itself reports termination problems.

**First choice is a short-prompt Countdown derivative.** Use `countdown_8k` numbers and target, Appendix H rules without demonstrations, explicitly specifying lexicographic index-pair order, larger operand first, operations \(+,-,\times,/\), positive integers through 2,000, prepend the result to remaining operands, depth-first traversal until first solution. Print each attempted operation, resulting ordered list and branch disposition. Generate canonical traces independently and select by Qwen-tokenized reference length alone, 4,096–16,384. This changes the benchmark and requires its own reported results.

For each emitted attempt, replay the search stack. Record arithmetic errors, incorrect restored operands, skipped/repeated branches and first divergence by reference step. Report correct required steps divided by all required steps, missing steps separately, and local validity among emitted steps. Never credit a shorter answer for omitting work.

An alternative is [Reasoning Gym Hanoi](https://github.com/open-thought/reasoning-gym/blob/main/reasoning_gym/games/tower_of_hanoi.py), [Apache-2.0](https://github.com/open-thought/reasoning-gym). Three pegs and nine or ten disks require 511 or 1,023 optimal move lines. Retokenize before inclusion. Its few distinct instances and likely difficulty make it a diagnostic only.

**Qwen3.5-4B competence and the two-bit gap are unknown.** No verified result establishes either.

## 3. What would justify another search?

The distinctive joint question is whether spending fixed state bytes now to postpone a growing KV cut destroys information needed after both schedules reach identical widths.

Measure this directly. From X’s chronological cuts exchange a state cut and a KV cut, recomputing each cut at first overflow in the new order. Preserve within-head precedence and all other ordering. Compare after both schedules reach the same widths on identical calibration prefixes. Record restored-operand logits and natural continuation errors. A persistent difference establishes a consequence of history that endpoint allocation misses.

I would **not yet propose a replacement score**. Age-aware pricing already gained only 0.2–1.2% in forecast damage. Signed margins and sampler disagreement have failed earlier tests. [GGA+PW](https://arxiv.org/pdf/2610.39931) already supplies gradient allocation and dynamic programming, [PM-KVQ](https://arxiv.org/pdf/2505.18610) progressive cache precision, and [joint quantization](https://arxiv.org/pdf/2611.38968) a static uniform grid. None establishes that exchanging irreversible state and KV cuts preserves later procedural decisions.

## 4. First look

Smoke-test one item, then 32 eligible items with paired seeds, fixed W4, exact runtime reference, 8/4, all-two-bit diagnostic and X at .60. Use natural generation through EOS or the established limit. Maximum 2,097,152 generated tokens requires 195 aggregate tokens/s for three GPU-hours before overhead. Check smoke throughput and reserve overhead before submission.

Preregister screening gates, separate from allocation constants. Reject this task if reference mean required-step accuracy is below 80%, or if the paired 95% interval fails to establish a two-bit deficit exceeding ten percentage points. Reject the proposed explanation for this pilot if the deficit disappears on emitted local decisions and consists entirely of missing steps. Proceed to the exchange test only if X also loses content. Forecast unknown.

Requirements:
- G-31 — “weight 는 그냥 최대한 최적으로 설정한 뒤에” — Fixed AWQ W4 throughout.
- G-99 — “긴입력 태스크는 잠시 미루고 긴출력에 집중” — Exclude long-input configurations and remove demonstrations.
- 12-24 02:20 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당” — Compare irreversible schedules under one measured cap.
- 12-26 18:33 — “강제로 끊어서 채점하는게 올바른 비교용인가?” — Natural answers, with missing work reported.
- 12-27 02:4x — “8비트 pw를 상한으로 두고” — Allocation starts at state 8+PW.
- 12-27 03:23 — “우리 kv 탐색공간은 2 3 4 이지 않나” — KV starts at four bits.
- 12-27 19:29 — “토큰단위는 나중에 추가하든가 해야지” — Individual state and K/V heads only.
- 12-28 06:13 — “어떤 기준을 가지고 state 와 kv를 낮출지를 결정할 수 있는게 우리 기여점” — Require evidence that changing the cut decision matters.
- 12-28 07:49 — “더 낮출수 없으면 끝내야 하지않나” — Stop at exhausted minimum-width memory.
- 12-28 15:50 — “지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임” — Require improvement over X itself.
- 12-28 21:44 — “정답률을 직접 사용하는방법이잖아” — Correctness is diagnostic and verdict only.
- 12-28 21:48 — “accuracy 만 보는게 아니라 토큰 로짓 등 모든 걸 고려해서” — Inspect restored operands, logits and generated decisions.
- 12-29 15:1x — “망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고” — Exclude added forgetting and termination-based allocation.