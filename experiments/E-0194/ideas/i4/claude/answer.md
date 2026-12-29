**1. What still costs accuracy when how a text ends doesn't matter**

There are three candidate explanations. Each predicts something the others don't, error by error along the output:

- **(a) Reach loss in the state.** A head stores a write as `S_t = codec(α_t(I−β_t k kᵀ)Ŝ_{t−1} + β_t v kᵀ)`. Rounding at width w adds noise of variance ∝ Δ_w² at every write, which settles at about σ_w²/(1−α²). A fact written at time s fades as α^{t−s}, so it can be read back only up to a lag of about L*(w) ≈ ½·ln(|v|²(1−α²)/σ_w²)/ln(1/α). Each bit removed shortens L* by about ln2/(1−α) tokens, so slow heads lose the most reach. Small writes rounded away (2610.15709) and erase that has to be redone (facts line 12) shorten it further. **Prediction:** the extra error at an output step grows with the lag since the tracked item was last updated, rises only after a state cut, and builds up over the cut's own time constant (the measured .18 → 1 curve).
- **(b) KV read noise.** Key rounding shifts each attention logit by about |q|·Δ_K, and it does so at every token. **Prediction:** the extra error is flat over lag and is set by the margin over competing keys (KV damage is flat from the first token, facts line 10).
- **(c) Feedback.** One wrong step corrupts the steps after it. **Prediction:** errors cluster after the first mistake and mostly vanish when the gold prefix is fed in.

The record supports (a) best for the state. Width changes how fast old content is lost, 162 slow heads carry 95 % of the KL, and errors from successive writes add up. But this was never measured on a task where ending doesn't matter, so it is still open.

There is a sign test. On a tracking task, faster forgetting should hurt long-lag steps, while on our present items it helps. A general loss therefore has the opposite sign to the ending gain the user set aside.

**2. The task**

- **Countdown and travel planning: rejected.** Success there means the search stopped. On our own Qwen3.5-4B run (E-0091 `hybrid_fp.md`), countdown 8K scored 52.5 %, with 50 % of texts capped at 9,216 tokens and 0.05 right among them. That is the same confound we are trying to escape.
- **Path traversal: rejected.** The 8K tier has a 12K-token input, which is long input (put off by G-99). The 2K tier's output is only about 2K tokens.
- **Use [LongProc](https://huggingface.co/datasets/PrincetonPLI/LongProc) ToM tracking, 8K tier** ([paper](https://arxiv.org/html/2501.05414v3)).
  - 100 items, input about 4.1K tokens, gold trace about 7.9K tokens (Llama tokens).
  - The trace length is fixed by the number of story steps.
  - Licence: Apache-2.0. The dataset card names upstream sources only for the other tasks; confirm in the repo that none applies to ToM.
- **Grading along the output.** LongProc scores only an exact match of the whole trace. Open 7–8B models average 3.8–5.3 % at 8K, so whole-trace match will be near zero. Instead, parse the output line by line and compare step j with gold step j. Record per-step accuracy, the index of the first wrong step, and, for every step, the lag since the queried agent or object was last updated (computed from the story).
- **Mode.** Use non-thinking mode, as E-0091 did, so the output is the trace itself and its length is set by the task. In thinking mode the ending confound comes back.
- **16K.** No published set fits a task-fixed output of 16K. Whether LongProc's generator can make longer stories is unknown. A code-execution trace generator of our own (gold trace from running the program) would have no licence issue. The existing execution sets I know are single short outputs.

**3. Score and search**

The search stays greedy. Order and search changes were worth only 1 to 3 % in forecast damage, and cross terms are about 0.

The score changes. It becomes a squared first-order price weighted by how much each token depends on old content:

- `p_{u,w} = ½ Σ_τ m_τ (g_τ·δ_{u,w,τ})² / Σ_τ m_τ`, for every state head and every KV head's K or V.
- m_τ = log p(x_τ | full memory) − log p(x_τ | memory older than ℓ removed).
  - State: replace the state at τ−ℓ with a fresh run over the last ℓ tokens.
  - KV: mask keys older than ℓ.
- ℓ = 2,048, the price's own window, so the weight covers exactly what that window misses.
- Calibration text only, no accuracy labels, nothing taken from how a text ends.

Why it should win there, following the user's 12-26 argument about the gradient:
- The gradient price averages over all tokens, and most tokens can be predicted from recent context.
- On a tracking task the graded tokens are the ones that depend on old content, so the gradient under-prices slow heads.
- This matches the measured fact that KL on fixed texts orders plans against answers.

Forecast: unknown. On every damage criterion so far, new prices tied the gradient price at rank correlation .97 to .99.

**4. First look, under 3 GPU-h**

- **Step 0 (no new generation).** Compute p and p_reach on the calibration texts already on file. If their rank correlation over all units is ≥ .97 (the level at which the published gradient cost tied ours), the score cannot change the order: drop step 4 and keep the task screen only.
- **Steps 1–3.** ToM 8K, 100 items, one seed, recommended sampler.
  - Arms: the unlowered ceiling (KV 4-bit + 8-bit state with PW), everything at 2-bit from token 0, X at .50, PM-KVQ at .50.
  - About 3.2M generated tokens. The 3-GPU-h limit holds if throughput is about 300 tok/s or more; our engine's throughput on this setup isn't on record, so check it before submitting.
  - Add a teacher-forced pass on the gold trace (prefill only). X's cut times depend only on memory, so this pass reproduces X's cuts exactly.
- **Step 4.** X with p_reach at .50, only if step 0 survives.

**Kill the task** if any arm ends below 95 %, or if the ceiling does not beat everything-at-2-bit on per-step accuracy with a paired 95 % interval that excludes 0.

**Kill reach (a)** if, in the teacher-forced pass, the 2-bit arm's extra error has a lag slope whose interval includes 0.

**Kill the idea in (3)** if:
- X and PM-KVQ differ by less than 2 points per step at .50 (the 0–2-point room already measured within the wall), or
- X with p_reach does not gain on steps with lag above ℓ.

My forecast for the direction: X loses to PM-KVQ on long-lag steps, because X lowers the slow heads and PM-KVQ keeps the 8-bit state. If that holds, it is the problem the squared price misses, and the contribution is its fix.

Nearest published work:
- LongProc shows accuracy falls along the output with gold prefixes, without compression.
- 2611.12127 and PM-KVQ test on ending-type tasks.
- 2610.15709 reports perplexity only.
- inside-deltanet-hybrids imposes a half-life but uses no quantization and no tasks.

None measures how state width affects reach on a tracking task.

Requirements:
- 12-29 15:1x: no credit for forgetting or ending sooner. Met by a task whose length is set by the task, the ≥ 95 % ended gate, and the sign test.
- 12-28 21:44, G-89: no accuracy in the score. m_τ and g come from calibration text.
- 12-26 02:41: the gradient's failure is named (it under-prices tokens that depend on old content) and tested in step 0.
- 12-26 22:3x / 12-26 18:33: natural answers, no forced cut. The trace's own end is used.
- G-99: long input put off. ToM input is 4.1K. Path traversal 8K (12K input) is rejected.
- 12-28 07:49: the text ends when everything is lowest and memory is full. Unchanged.
- 12-27 19:29 / 19:35: units are one state head and one KV head's K or V. No token position.
- 12-27 03:23, 12-27 02:4x: KV 4/3/2 starting at 4. State capped at 8-bit + PW.
- 12-28 01:15: cap is a ratio (.50) of the memory with nothing lowered.
- 12-28 00:38 conflicts with `question.md`: it limits runs to the three published baselines, but the question asks for the ceiling and all-2-bit arms. Here they serve only as the task check, not as rivals; ask the user before running them.
- 12-26 20:31: PM-KVQ and the gradient price are the base. The added part is m_τ.
