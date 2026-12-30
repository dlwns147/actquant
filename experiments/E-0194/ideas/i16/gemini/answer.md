### 1. User goal, established results, and what `facts.md` omits

The user wants a principled, label-free score and dynamic allocation method that jointly lowers recurrent-state heads (768 heads, 8/6/4/3/2 bit + PW) and KV head units (64 K/V units, 4/3/2 bit) under fixed memory caps (.50 and .60), beating X itself rather than merely out-utilizing rivals. They ruled out: crediting allocation for faster ending/forgetting unless shown general across long-output tasks; using accuracy inside the score; token-position/KV-block units; slow LLM-judge tasks; math-only evaluation; and leaving gs14 or Slurm idle.

Results establish that **all three thinking-on benchmarks lose no content under X**: among ended texts, MATH and ZebraLogic are 96–100% right in every arm, and KOR-Bench logic (r3948, 208 items, .50) is −1.1 [−7.0, 4.3] (n = 186). Only **interleaved counters** (thinking off, far-back self-recall) shows real content loss: uncompressed vs X is +8.8 pp at 420 lines .50 (72.1 vs 63.3) and +9.2 pp at 720 lines .50 (54.1 vs 44.9), where fill (`G`, rounding state once per 9 writes + refitted prices) beats X by +3.8 [2.0, 5.8] (48.7 vs 44.9) via form preservation (77 → 8 broken texts).

Five facts in `results.jsonl` omitted by `facts.md` are decisive:
- **Direct search cannot beat X on average-token KL** (r3823: held-out 0.998 of X).
- **K-cache, not V-cache, carries recall loss**: on counter recall tokens (r3617), protecting all 32 K units at 3-bit removes 75% of KV-2-bit recall KL vs 25% for V, while X’s top-7 KV units leave 69% behind.
- **KV vs state price scaling never beat X on 420 counters under X** (r3609: KV price ×0.25/×4/×8 gave 62.2/60.4/58.3 vs 63.3), and shuffling KV cost only −1.6 pp (.50) vs −25.9 to −36.8 pp for shuffling state (r3581).
- **Fill cuts state KL by 52–67%** (r3857, r3861), shifting the true state-vs-KV balance and leaving +4.4 [2.9, 5.8] pp between uncut fill-8-bit (53.1%) and `G` (48.7%) on 720 counters (r3926).
- **Bytes per nat are skewed 17×**: at X’s end plan (r3832), 2→3-bit state cuts KL 22% for 0.55 MB while 2→3-bit KV cuts KL 25% for 9.7 MB.

### 2. Competing causes of the impasse

- **H1 (Task-structure mismatch):** Every published task that passed the 4B uncompressed gate was thinking-on, where answers are solved early and long tails are self-checking; compression perturbs stopping, not content. Thinking-off published 8K tasks (ToM, countdown) failed 4B’s capability gate (33%), and LongGenBench 16K failed completion (79.7%) and needed a judge. *Predicts:* only thinking-off (or direct multi-step) tasks with far-back self-dependency at 4K–12K tokens expose content loss.
- **H2 (Average-token KL hides rare recall tokens):** >95% of calibration tokens are locally predictable, so X’s average-token gradient price is near-optimal for average KL (r3823) but under-prices recall-critical K heads relative to state—especially under fill, where state damage halves. *Predicts:* on 720 counters under fill, shifting bytes from state/V into K lowers recall-token KL and raises right lines over `G`.
- **H3 (Head-level score ceiling at .50):** With the lowest-width floor already at 0.535, almost all units hit 2-bit before the end; no state-vs-KV head queue can beat `G` by ≥2 pp. *Predicts:* every shifted queue ties or loses to `G`.

**Best supported:** **H1** clearly explains why KOR-Bench logic failed on content; **H2 vs H3** is still untested under fill (r3609 tested X, where 77/100 texts collapsed in form and K was bundled with V).

### 3. What follows: the ONE test to run first

Do **not** wait for another published task before testing H2 vs H3. Run a **byte-matched state-vs-K/V exchange test on 720 interleaved counters under fill (`G`) at cap .50** (100 texts, Qwen3.5-4B W4, same packed/fake codec and fill period 9 as r3926):

- **Arms** (exact same `.50` cap, fill codec, single priority queue, zero benchmark labels):
  1. `G` (control): fill + existing fill-priced queue (on file: 48.7% right lines).
  2. `G_K+`: multiply all 32 K-unit prices by $\alpha = 4$ (V and state unchanged; motivated by r3617’s 75/25 K/V recall split).
  3. `G_KV+`: multiply all 64 KV-unit prices by $\alpha = 4$ (state cut earlier).
  4. `G_S+`: multiply all 64 KV-unit prices by $\alpha = 0.25$ (KV cut earlier; exact bracket of r3609).
- **Companion zero-label diagnostic (0.2 GPU-h):** replay the four queues on 32 uncompressed 720-counter trajectories and measure teacher-forced KL specifically on **read-back value tokens** (distance >32 lines ≈ >512 tokens, the slip knee of r3567/r3570).
- **Cost:** ~1.1–1.4 GPU-h (3 new generation arms × 0.35 h + 0.2 h replay; ~15 min wall clock on 8 gs14 cards).
- **Forecast:** Unknown whether `G_K+` clears +2 pp (r3609 saw −1.1 to −2.9 pp on 420 lines without fill or K/V split; r3617 + r3857 give `G_K+` +1.0 to +2.5 pp if H2 holds, ≤0 pp if H3 holds).
- **Kill rule:** Kill H2 (head-level state-vs-KV reweighting) if **every** shifted arm has paired `arm − G` upper 95% CI < +2.0 pp on right lines AND < +1.0 fewer new recall errors/100 lines at distance >32, AND best recall-token KL drops <5% vs `G`.
- **After each outcome:**
  - *If `G_K+` (or another arm) wins (point ≥ +1.5 pp, 95% CI > 0, recall KL ≤ 0.95×):* immediately build and test the **long-range-attention-weighted first-order price** (weighting each calibration token $t$ by the fraction of full-attention mass on keys >512 tokens back—label-free, same byte unit for state and KV) against `G` and `X`.
  - *If killed (H3 holds):* head-level state-vs-KV pricing is at its ceiling at .50; stop hunting for a new head-level price, make **fill + unified queue** the method, run settled rivals under fill, and ask the user whether to relax a scope constraint (token-level KV or 9B).

**In parallel (15 min on gs14, non-blocking):** gate the untested, rule-graded, thinking-off tasks of **LongProc** (Ye et al., arXiv:2501.05414)—**`travel_planning` (8K)** (multi-step DFS trace + final itinerary verified by deterministic flight/stay rules) and **`pseudo_to_code` (2K)** (line-by-line C++ translation where later code references earlier generated definitions, verified by unit tests; fits Qwen3.5-4B’s code strength). Gate bar: ≥50% uncompressed accuracy, ≥90% completion, then X at .50 loses ≥5 pp content.

### 4. What NOT to do now, and wrong earlier decisions

- **Do not run:** more thinking-on benchmarks for content; more average-token KL surrogates/searches (closed by r3823); LLM-judge tasks (LongGenBench 16K, HelloBench); token-position KV units; added-forgetting scores; or an unapproved 9B switch.
- **Wrong/obsolete decisions (`decided.md` 18:53):** (1) Picking LongGenBench 16K ignored the fast/rule-graded constraint and failed its own gate; (2) treating KOR-Bench logic as a content test is now refuted by r3948; (3) gating Codex’s paired state-vs-KV exchange behind finding a new published task stalled score progress despite 9.2 pp of existing room on 720 counters.

### 5. Specific question, nearest work, and user question

The asked question is right, provided the score test on 720 counters runs **now** in parallel with the 15-minute LongProc gate rather than behind it.

**Nearest published work:** **PN-Mix** (arXiv:2610.19605) allocates mixed-precision *key* cache by pair-norm on long outputs, but has no recurrent state, no dynamic lowering, and no equal-peak budget. **PM-KVQ** (arXiv:2505.18610v2) lowers KV only on a fixed state. **arXiv:2611.38968** uses static uniform KV/state widths plus a 16-bit residual exceeding native state size. **KV-COBRA** (arXiv:2609.24298) and **Retention Geometry** (OpenReview:ZVWlmI6jIq) show average-token PPL/KL misranks retrieval-sensitive compression, but neither addresses joint dynamic state + KV allocation.

**Question for the user:** If LongProc `travel_planning` and `pseudo_to_code` also fail the 4B uncompressed gate, should we use interleaved counters (plus one additional rule-graded self-recall task) as our main content benchmark on 4B, or allow evaluating content on Qwen3.5-9B?

Requirements:
- 2026-12-28 15:50 "우리만의 기여점을 계속 찾아서 테스트 해야함 지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임" — First test directly tests whether a state-vs-K/V score change beats our own `G`/`X`, not just rivals.
- 2026-12-28 21:44 / 21:48 "정답률을 직접 사용하는방법이잖아" / "accuracy 만 보는게 아니라 토큰 로짓 등 모든 걸 고려해서" — Uses teacher-forced recall-token KL and proposes a label-free long-range-attention-weighted price.
- 2026-12-29 15:1x "망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고 지금 태스크가 출력을 잘끊어야 정확도가 오르는거지" — Stops using thinking-on tasks (including KOR-Bench logic) to judge allocation; excludes forgetting.
- 2026-12-29 23:41 "토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까" — Keeps units strictly at 768 state heads and 64 KV head K/V units.
- 2026-12-30 13:44 "그리고왜 9b로 갑자기 넘어가는 거지 근본적인 해결책이나 원인을 안찾거?" — Keeps all tests on 4B; 9B is only raised as a user question if published 4B tasks fail.
- 2026-12-30 17:08 / 19:2x "여러가지 테스트 해서 뭘로 사용할지 제안해" / "굳이? 왜 오래걸릴 만한 태스크를 쓰는거지" — Drops LLM-judge benchmarks and gates fast, rule-graded LongProc tasks in parallel.
- 2026-12-30 19:29 / 19:31 "GS14 는 왜 다안쓰고 있는거지?" / "slurm 도 잘 안쓰고" — Runs the 15-minute LongProc gate and the 1.4 GPU-h counter exchange test in parallel so cards stay full.
