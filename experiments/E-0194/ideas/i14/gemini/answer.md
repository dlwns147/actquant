### 1. User Goals, Constraints, and What the Results Leave Out
The user wants a principled, non-heuristic **method** (score, search, or hardware-friendly codec) for **dynamically shrinking recurrent state and KV cache together during generation under a fixed memory cap** (2026-12-24, 12-27, 12-28). They explicitly rejected claiming X’s lead over poor-utilization baselines as a contribution (12-28), ruled out added forgetting unless general across long-output tasks (12-28, 12-29; step 268 killed it on counters, −21.2 pp), accuracy-in-the-score (12-28), head grouping (12-27), token-position KV cuts (12-29), shared memory pools (12-28), and jumping to 9B before solving the root cause (12-30). They doubted key-row pruning (12-30), set settled caps (.50/.60/.70/.80 of uncut memory, ≤128-token exact window), required PW in every arm (8→2 bit state, 4→2 bit KV), and explicitly allowed hardware-friendly codec changes (G-97, 12-19).

The results establish that X beats published rivals mainly by lowering state to buy reach, while under the every-step re-encoding rule (`each`), order/score search is exhausted (steps 293–294, 298b, 301: <1% KL room). **Three crucial facts from `results.jsonl` are omitted or under-played in `facts.md`:**
1. **Why re-pricing (`G`) worked under `fill` (−7.7% KL at 4K, −3.1% at 8K) after failing under `each`**: Under `each`, every write re-encodes the state and triggers scale-feedback runaway (step 242: 91–92% of 4-bit error in L0h16/17), causing X’s first-order gradient price to miss whole-state KL by **5.4× at 4-bit** (14 vs 75 m nats) and **1.9× at 3-bit** (26 vs 49, step 300a). Under `fill` (folding once per 9 writes), 4-bit KL drops **16×** (0.062×) and 3-bit **3.8×** (0.263×) while 2-bit drops only 1.5× (step 299) and KV is unchanged; the gradient price suddenly calibrates to **0.90 / 0.95 / 0.97** of measured KL at 6/4/3 bit (step 300a), shifting the true state-vs-KV trade-off.
2. **Step 304’s "uncut" arm was broken by `each` itself**: At 720 counter lines (~12,050 tokens), "uncut 8-bit `each`" broke format in **81/100** texts around ~8,700 tokens—identical to compressed X (**80/100**)—whereas compressed `F` (`fill` at .50) broke format in only **8/100** and gained +6.8 [+4.8, +8.8] in Q4. Comparing X to uncut 8-bit `each` (+2.3) hides `each`’s own 8-bit accumulation (2.17 vs 0.98 m nats/tok at 8K before any cut).
3. **`fill` cuts state-write kernel time 2.8×** (29.66→10.65 ms/step, step 300 smoke), attacking the 72% state-write bottleneck (step 179 profile), and **has never been tested on MATH/ZebraLogic**.

### 2. Competing Explanations of What Stands in the Way
- **H1 (Closed-loop re-encoding threshold + price miscalibration)**: Re-encoding every write (`each`) compounds rounding and scale feedback with length; past ~8.7K tokens it degrades coherence/format even at 8-bit, and its nonlinear error breaks first-order pricing. `fill` suppresses the loop and restores linear price calibration (`G`). *Predicts*: (a) on MATH/ZebraLogic at N8/N16 (.50/.60), `G` beats X by ≥3 pp (fewer stalled texts, mirroring how removing the queue in step 207 cost −5.0/−8.2 pp); (b) on 720-line counters, true uncompressed FP32 and uncut 8-bit `fill` beat uncut 8-bit `each` by ≥8 pp with ≤15/100 format breaks.
- **H2 (Length-wall ceiling on MATH/ZebraLogic)**: At .50, 32–40% of X’s texts hit the hard byte wall while 96–100% of finished texts are already right; step 257 found X at .80 scored at .50 reach gains only +1.5 / +3.2 / −3.2 pp (all n.s.). *Predicts*: `G` stays within ±2 pp of X on MATH/ZebraLogic N8/N16 despite cutting KL 28–37% and fixing 720-line counters.

H1 is established for KL and long-horizon counters; H2 is well supported for MATH/ZebraLogic but untested under `fill`.

### 3. Solution and the ONE Test to Run First
**Method `G` (Periodic-Fold Joint Dynamic Quantizer)**:
- **State codec (`fill`)**: 768 GDN heads start at 8 bit with an 8-slot FP8 PW queue plus a fold counter `c ∈ {0..8}` (3,840 B/row charged). For `c = 0..7`, append `(k_t, v_t, β_t, a_t)` to slot `c` without re-encoding `S_code`; reads evaluate `decode(S_code)` plus the `c+1` queued writes. At `c = 8`, fold all 9 writes in order, refit scales once, re-encode `S_code` at `w_h ∈ {8,6,4,3,2}` (nearest at 8/6/4/3 bit; quad dither at 2 bit; least-squares write constants `b, c` fit on calibration texts under `fill`), reset `c = 0`.
- **KV codec**: 64 KV head-tensors (8 layers × 4 heads × K/V), rotated KIVI g128 + block signs, `w ∈ {4,3,2}` starting at 4 bit, ≤128-token exact window.
- **Joint price & online queue**: On 32 non-benchmark calibration texts under `fill`, measure per-token first-order KL cost `Δ_u(w→w') = 0.5·E[(g_u·δ_u)²]` and freed bytes `B_u(w→w'; T)` (constant for state; linear in `T` for KV). Whenever live bytes reach `r·M_uncut(T_target)`, lower the single admissible unit minimizing `Δ_u / B_u`. Stop when full at all minimum widths. Zero hand-set constants (menu, caps, window are user-set; `D=8` is published PW-S8).

**ONE test to run first (~2 GPU-h)**: MATH + ZebraLogic **N8** (200 items × 2 seeds = 400 texts) at caps **.50 and .60**, comparing **`G`** (already priced in step 300e) against **`X`** (already scored: 58.2% at .50, 66.5% at .60).
- **Kill bar**: Paired 95% CI upper bound of `G − X` `< +3.0 pp` at **both** .50 and .60 (or upper bound `< 0` at either).
- **Forecast**: **Unknown — measure `G` first.** Step 207 (`V − X = −5.0/−8.2 pp`) and `G/X` KL `.634` point up; step 257 room (`+3.2 / +1.5 pp` n.s.) points near zero.
- **Next steps**:
  - **Pass (`G − X ≥ +3 pp`, CI > 0)**: Run `F` at N8 .50/.60 (~2 GPU-h) to separate `fill` from `G`’s re-pricing; replicate `G` at N16 and N4; fix the engine’s duplicate queue buffer to verify equal measured peak memory; run settled rivals under `fill` as well.
  - **Kill**: Stop searching for accuracy gains on MATH/ZebraLogic under this menu; run a 1-GPU-h 720-line counter check (`uncompressed FP32`, `uncut 8-bit fill`, `G`) to verify H1, then ask the user the scope question below.
  - **Unresolved**: Run `G` at N16 .50/.60 (~3 GPU-h), where `fill`’s KL drop is largest (0.380×).

### 4. What Not to Do Now & Earlier Decisions That Were Wrong
- **Do NOT do now**: Do not run `F` before `G` (even though `F` specs exist), do not run counter rivals under `fill` before testing N8 main tasks, do not run more score/order searches under `each`, and do not run key-row pruning (`M`), forgetting, token-position KV cuts, shared pools, or 9B. With ~130 GPU-h left, only `G` on N8 decides the whole direction.
- **Wrong earlier decisions**: (1) **Step 304 (`decided.md` 15:56)** treated uncut 8-bit `each` as the task ceiling and dropped 720-line counters when it failed the 55% gate (51.1%, 81/100 format breaks), mistaking `each`’s own failure for a ceiling. (2) **Declining `G` for `F` on accuracy (`decided.md` 15:56)** put a published write rule (`fill`) ahead of our actual joint re-pricing contribution (`G`), which already beat `F` at both 4K and 8K.

### 5. Right Question, Nearest Published Work, and User Choice
The header question in `question.md` (why HX1017 is best via forgetting) is already answered and retired. **The right question is**: *Does eliminating per-step re-encoding (`fill`) and re-calibrating the joint KV+state price under it (`G`) lift accuracy on long-output tasks (N8–N16 MATH/ZebraLogic and long-horizon recall), or are MATH/ZebraLogic at .50/.60 already at their length-wall ceiling?*

**Nearest published work (opened on the live web & `near.md`)**:
- **PACE** (arXiv:2610.29545) and **LeapQuant** (arXiv:2609.38166) both buffer updates and re-encode recurrent states periodically to curb error accumulation (static 4/8-bit or 8-bit state). Neither performs online dynamic precision lowering jointly with a growing KV cache under a fixed memory cap, nor derives a calibrated joint state-vs-KV price under periodic folding.
- **GGA+PW** (arXiv:2610.39931) uses static gradient allocation with every-step folding (`each`), no periodic folding, and no joint KV allocation. **PM-KVQ** (arXiv:2505.18610) lowers KV progressively with no state compression. **arXiv:2611.38968** selects static uniform widths via NLL with 16-bit error feedback (exceeding 16-bit state bytes).

**Question for the user**: If `G` cannot beat `X` on MATH/ZebraLogic at N8/N16 because those tasks are already at the .50/.60 length wall, should we validate `G` on a long-horizon fidelity task (such as 720-line counters with a true FP32 ceiling) or change the setting (e.g., token-level KV, shared memory pools, or 9B)?

Requirements:
- 2026-12-19 ("같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨"): met by `fill` (periodic folding), which cuts state-write time 2.8× and requires fixing the engine's duplicate queue buffer.
- 2026-12-24 ("정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥"): met by `G`’s unified online state+KV lowering queue under settled caps.
- 2026-12-28 ("아니 문제설정이랑 실험 결과랑 상관없이 아직 우리만의 기여가 없음 내말은 방법같은거에" / "지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임"): met by testing `G` (periodic-fold joint re-pricing, not just `fill`) directly against `X` and later against `fill`-matched rivals.
- 2026-12-28 ("정답률을 직접 사용하는방법이잖아"): met by calibrating `G`’s prices solely on 32 non-benchmark texts.
- 2026-12-29 ("망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고" / "토큰 단위는 지금 규려할게 아니라니까"): met by excluding added forgetting and token-position KV cuts.
- 2026-12-29 ("기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지"): met by testing `G` on N8 accuracy with a strict +3 pp kill bar.
- 2026-12-30 ("왜 4k로만 판단하고 잇는 거고 왜 손실이 저장할때만 생기는 거지? ... 저장 손실에 대한 근본적인 해결책이 뭔데?" / "그리고왜 9b로 갑자기 넘어가는 거지"): met by testing `G` at N8 (not 4K), targeting the per-step re-encoding loss, and keeping 9B off.
