### 1. General Loss Mechanism (Competing Accounts and What Remains Open)

On MATH and ZebraLogic, 96–100% of finished answers are right in every arm, so allocation is confounded with termination. On a task whose output length $L$ is fixed by the procedure itself, three accounts compete for how lowering state heads and KV heads under a fixed cap $B$ degrades content:

- **M1 (Recurrent write-law distortion vs. flat KV read noise — best supported):** In Qwen3.5-4B’s Gated DeltaNet update $S_t = M_{t-1} + D_t + E_t$, $M_t = \mathrm{codec}_w(S_t)$ with $D_t$ computed from the *stored* $M_{t-1}$, lowering a state head $h$ at token $t_0$ re-injects quantization error $e_{h,t} = \mathrm{codec}_w(S_{h,t}) - S_{h,t}$ into the recurrence every step. This splits into: (i) *coherent noise buildup* through $\prod_{s=\tau}^t \Phi_{h,s}$ (measured accumulated/independent readout error $1.7\times$; damage rate ramping $0.18 \to 0.36 \to 0.81 \to 1.00$ from $64$ to $2{,}048$ tokens after a 4-bit cut), and (ii) *systematic write-law bias* (swallowed updates/old-content loss: median correction $0.04, 0.20, 0.10$ at $4, 3, 2$ bit; top decile $0.89$ at 3 bit). Crucially, E-0194 steps 43 and 55–60 already proved this causes non-termination *content* failure: during structured JSON answer writing, old-content loss in 17 heads of layers 16–23 dropped formatting log-odds by $-2.76$ (missing commas $7.4\%$ vs. $1.5\%$), while exact writes during answering restored $100\%$ accuracy. By contrast, lowering a KV head $k$ injects a *read-once* perturbation $(\Delta K, \Delta V)$ in $\mathrm{softmax}(q_t^\top(K+\Delta K)/\sqrt{d})(V+\Delta V)$ whose damage rate is flat from token 1 and stays out of the state (state damage stays $80\%$ in state, $1\%$ in KV).
- **M2 (Local additive KL):** Predicts state and KV cuts act identically per token once scaled by local Fisher sensitivity. Refuted: fixed-text squared first-order price overpredicted queue shrinkage (V), 3-bit dither (T), and write correction ($+6$ to $+10$ forecast vs. $+2.3$ measured) and failed to rank static plans.
- **M3 (Autoregressive trajectory compounding):** In a sequential procedure, one wrong read at token $t$ writes a wrong symbol into clean future KV and state, corrupting all steps $t' > t$.

**Open cause:** Why fixed-text first-order prices overpredict V, T, and write correction—whether from time-held buildup, self-conditioning (M3), or signed write-law bias—remains unmeasured on a task where ending is not the bottleneck.

---

### 2. Long-Output Benchmarks, Score/Search, and Cheapest First Look

**Tasks (4K–16K task-set output, rule-graded along output, natural answers, short input):**
1. **LongProc** (`PrincetonPLI/LongProc`, arXiv:2501.05414, **Apache-2.0**): deterministic rule-graded procedural traces with an 8K-output tier. Best fits for short input + long output are **`path_traversal` (8K)** (city-graph trace, exact match per hop), **`tom_tracking` (8K, ~8.2K out)** (stepwise belief/location trace, exact match per step), and **`travel_planning` (8K, ~5.2K out)** (constraint-checked itinerary). Exclude `html_to_tsv` (16K input) and screen `countdown` 8K (~6.5K input per G-26) to keep inputs $\le 2\text{K}$.
2. **LongGenBench** (`mozhu/LongGenBench`, ICLR 2025, **CC-BY-ND-4.0**, evaluation use only): 4K/8K/16K outputs from short prompts (~0.2–0.5K input) with periodic rule-checked constraints along the output.

*Reading error along the output:* Grade (a) **first-error survival** (token index of first rule violation), (b) **step-wise validity in 1K-token bins** ($0\text{–}1\text{K}, \dots, 7\text{K}\text{–}8\text{K}$), and (c) full-output exact match conditioned on natural completion.

**Score and Search vs. Squared First-Order Price + Greedy (`X`, GGA+PW, PM-KVQ):**
- **Honest verdict on what might not win:** Within fixed-text KL, GGA Eq. 8, `X`, replay-propagated error (`lup1`), and age-weighted curves all agree at $\rho = 0.97\text{–}0.99$ and differ by only $0.2\text{–}1.2\%$ in forecast damage. If content loss on LongProc tracks local variance, **nothing** will beat `X` meaningfully.
- **The one concrete candidate that differs:**
  1. *Score (bias-explicit state cost):* On structured writing (E-0194 steps 58–60), DB7 (squared first-order price) cut 17 bias-sensitive heads to 2 bit and broke syntax. Separate each state head’s calibrated write-law drift $\mu_{h,w}$ (mean contraction/old-content loss on calibration text) from residual variance $\sigma^2_{h,w}$, scoring total propagated readout distortion $\frac{1}{2}\mathbb{E}[\|J_{h,t}\,\Delta r_{h,t}^{\text{bias+var}}\|^2]$ where bias accumulates linearly ($\propto 1/(1-\bar\alpha_h)$) rather than $\sqrt{t}$, paired with write correction $(b,c)$ to test whether bias removal collapses the gap.
  2. *Search (slope-aware horizon scheduling):* Myopic greedy (`X`) divides KV damage by bytes freed *at* $t$, $t\Delta b_k$. Because a KV cut also lowers the *future* fill slope by $\Delta b_k$ over $[t, L]$ whereas a state cut frees only a constant $\Delta B_h$, a horizon Lagrangian scheduler minimizing $\int_0^L \sum_u D_u(t)\,dt$ subject to $B_{\text{state}}(t) + t\cdot r_{\text{KV}}(t) \le B$ values a KV cut’s relief by $\Delta b_k \int_t^L \tau\mu(\tau)\,d\tau$ vs. $\Delta B_h \int_t^L \mu(\tau)\,d\tau$ for state, cutting cheap KV heads earlier to protect slow state heads across the middle of the trace.

**Cheapest First Look (< 3 GPU-h):**
- **Setup:** Qwen3.5-4B (W4 fixed, stock sampler, natural answers, cap 10,240 tokens, PW in every arm, $\le 128$ exact recent KV tokens). Run 64 items each of LongProc `path_traversal` 8K and `tom_tracking` 8K (128 items × 1 seed; ~1.0M tokens/arm $\approx 5\text{–}10$ min/arm on 1 GPU).
- **5 arms (~0.8–1.2 GPU-h total):** (1) Uncompressed (`K4+S8`), (2) Floor (`K2+S2`), (3) `X` at `.60` cap (chosen so the `.50` wall does not truncate outputs before 8K), (4) `PM-KVQ` on fixed 8-bit state at `.60`, (5) `X` with state-head ranks shuffled at `.60`.
- **Kill numbers:** *Task killed* if `K4+S8` exact match $< 30\%$ (or final-2K step accuracy $< 60\%$), OR `K4+S8` minus `K2+S2` $< 10$ pp on step/prefix survival, OR $> 20\%$ of failures are non-termination. *Idea killed* if `X` is within $2$ pp of `K4+S8` or within $2$ pp of shuffled `X`.
- **Forecast:** Unknown; measure the 5-arm screen first (no LongProc accuracy exists on Qwen3.5-4B under dynamic quantization).

---

### 3. Record and Literature Check

- **Nearest published work:** **PM-KVQ** (arXiv:2505.18610) lowers KV progressively by block sensitivity + RoPE calibration, with no recurrent state or fixed-length procedural grading. **arXiv:2611.38968** does static uniform joint KV+state grids with a 16-bit residual (exceeding 16-bit state bytes), no dynamic lowering, no per-head widths. **arXiv:2612.29580** / **2611.12127** study bf16 state rounding on overthinking/caps, not sub-8-bit content fidelity. **arXiv:2610.15709** (BDR+LRB) and **2611.01864** study coherent state write errors statically on PPL/NIAH, not joint dynamic KV+state lowering. **LongProc** (arXiv:2501.05414) has not been used to isolate dynamic state vs. KV precision loss.
- **Limit discrepancy:** `question.md` asks for 4K–16K task-set outputs, whereas `CHARTER.md §3b` still lists only MATH/ZebraLogic; `G-27` already approved LongProc, and `G-99` requires filtering out long-input subtasks (e.g., `countdown` 8K’s ~6.5K input).

Requirements:
- 2026-12-29 15:1x ("망각을 잘해서... 분배랑은 상관 없고... 일반적으로 적용되는게 아닌거 같은데?"): Excluded added forgetting and termination-based scores; targeted fixed-length procedural content fidelity.
- 2026-12-28 08:5x, 09:0x, 15:50 ("우리만의 기여가 없음... 기존 방법들이 utilization 을 잘못하는 거임"): Tested whether `X` itself has headroom against uncompressed and shuffled controls before claiming any new method.
- 2026-12-28 21:44, 21:48 & G-89 ("정답률을 직접 사용하는방법이잖아... 토큰 로짓 등 모든 걸 고려"): Kept accuracy out of all candidate scores; derived bias/variance and slope-aware costs from calibration dynamics only.
- 2026-12-26 22:37 ("강제로 끊는게 의미가 있냐"): Used natural answers with a non-binding 10,240-token cap; no forced cuts.
- G-99 (2026-12-20) ("긴입력 태스크는 잠시 미루고 긴출력에 집중"): Restricted LongProc selection to short-input ($\le 2\text{K}$), 8K-output procedural tasks (`path_traversal`, `tom_tracking`, `travel_planning`).
- 2026-12-27 19:29, 19:33, 19:35 ("토큰단위는 나중에... 묶으려고 하는데... kv 는 헤드단위로"): Kept decision units as individual state heads and individual KV heads (K, V); no grouping or token-position eviction.
- 2026-12-27 02:4x, 03:23 & 2026-12-28 08:28 ("8비트 pw를 상한... kv 2 3 4... PW는 모든 state quant에"): Used state {8,6,4,3,2}+PW from 8 bit, KV {4,3,2} from 4 bit, and PW in every arm.
- 2026-12-28 01:15, 07:49 ("비율로 해라... 최근 128토큰... 더 낮출수 없으면 끝내야"): Used `.60` ratio cap with $\le 128$ exact recent KV tokens and stop-when-full rule.
- 2026-12-28 08:19, 08:57 ("망각을 다 넣어서 잴 이유가 없고... 휴리스틱은 좀 치우고"): Excluded added forgetting and hand-tuned thresholds.
- G-97 (2026-12-19) & 2026-12-27 19:46 ("하드웨어 친화적이어야 됨"): Kept existing packed head-wise KV and PW state codecs unchanged.
