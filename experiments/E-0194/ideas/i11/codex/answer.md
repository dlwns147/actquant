## 1. What makes the cuts expensive?

**My leading explanation is repeated loss of retained information at 2 bits, and amplification of rounding noise by scale refitting at 3 bits.** These are distinct mechanisms. Neither has yet been shown to explain the aggregate KL deficit.

Write \(A_t=\alpha_t(I-\beta_t k_tk_t^\top)\). For identical input streams, the accumulated state error satisfies

\[
E_t=E_{t-1}A_t+r_t,\qquad
E_tq_t=\sum_{i\le t}r_iA_{i+1}\cdots A_tq_t.
\]

Here \(r_i\) is the actual local storage error, including correction. A component proportional to old content compounds coherently along slowly contracting directions. At a loss of .01 per write, its additional retention factor after 128 writes is \(.99^{128}=.276\). The same mechanism matters little where the original state already forgets rapidly.

But X already measures accumulated errors. Persistence alone cannot explain the 2.4× underestimate. The rivals are inaccurate first-order propagation, calibration mismatch, and feedback through subsequent layers.

**One discriminating measurement.** On the same eight texts and gradual trajectories, record local residuals, scales and transition matrices. Replay each implicated head with identical inputs. Factorially remove the residual's old-state component conditional on decay and innovation by least-squares projection, and substitute scales from the unrounded trajectory. Measure read error, X's first-order prediction and actual downstream KL for each intervention. Use diagnostic replay only.

The first intervention should dominate for slow 2-bit heads, the second for expensive 3-bit heads. If replay predicts damage accurately but actual KL exceeds it, investigate downstream linearization. If the discrepancy disappears on identical texts, investigate calibration. Step 242 supports the scale mechanism in two heads only. Giving old content back directly already collapsed.

## 2. Change the cost of retaining precision

I would test **sharing the original PW keys while representing each head's subsequent erase operations independently**. The opportunity comes from Qwen3.5-4B's [16 recurrent key heads and 32 value heads](https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/config.json). Verify the actual key mapping and packed duplication first.

Ordinary PW cannot simply alias its evolving keys because sibling heads have different transitions. Instead, for the eight pending writes store their original FP8 key columns \(K\) once per physical key head. Per value head store FP8 write columns \(U\) and a triangular coefficient matrix \(C\), such that the pending state is

\[
P=UCK^\top.
\]

Initially each new write has its own unit coefficient. On receiving key \(k\), append it to the basis. Replace the existing coefficient rows by

\[
C'=[\,\alpha C,\;-\alpha\beta C(K^\top k)\,].
\]

Append the new unit row and corresponding write vector. Fold the oldest transformed branch into the historical matrix using X's existing correction and quantizer, then delete its row and oldest basis column. Triangularity makes that deletion exact in real arithmetic. Compute the temporary ninth column in registers. Leave all eight pending writes intact.

This is an algebraic representation of PW. FP8 input rounding and coefficient arithmetic still require verification. The previous deferred-commit failures retained an obsolete historical grid. Here historical state is rewritten every step.

With FP32 coefficients, the 36 triangular entries cost 144 bytes per value head. Sharing eight 128-byte keys saves 512 bytes per value head before scale accounting. Conservatively retaining existing scale storage yields **282,624 bytes across 768 heads**, enough for 220 avoided 3→2 cuts at 1,280 bytes each, or 138 avoided 4→3 cuts. Charge padding and scratch against measured peak.

Keep X's joint marginal-price queue, recompute its memory ledger, and cut only when the new ledger reaches the original cap. No sibling widths are tied. The extra work consists principally of eight key dot products, a triangular matrix-vector product and reconstructing the departing key. Measure packed throughput.

## 3. Cheapest decisive test and forecast

Before implementing the kernel, replay X with exactly 282,624 bytes of virtual state credit, ordinary PW and unchanged prices. Use step 294's held-out gradual-queue protocol, N4 .50, from half the state's freeable bytes through X's original endpoint. Pair by text. This isolates what the representation could buy if numerically faithful.

**Kill this queue-preserving proposal if the lower 95% confidence bound on KL ratio exceeds .90.** If promising, implement the factorization and require an upper bound below .90 at equal measured peak, including numerical losses. Compare against ordinary PW at identical widths separately.

Forecast unknown. The credit exceeds the 207,360 bytes needed to protect all 162 slow heads at 3 bits at the endpoint. Step 296's 22% recovery from upgrading all 433 establishes room, without establishing the trajectory gain. Step 294 makes another fixed-price adjustment unattractive.

[GGA+PW](https://arxiv.org/pdf/2610.39931) propagates individual vector pairs. [Gated DeltaNet](https://arxiv.org/pdf/2412.06464) supplies the triangular algebra. [DeltaLog](https://arxiv.org/pdf/2608.15533) shares keys across value tiles within a head. The proposed distinction is sharing original keys across differently gated heads while preserving rolling PW and spending the savings on gradual precision retention. [Scale-state feedback](https://arxiv.org/pdf/2610.15139) already establishes the competing instability mechanism.

KL remains a screening endpoint. Confirm content, generated tokens, logits and accuracy against X and the requested baselines before claiming improvement.

Requirements:
- 2026-12-24 02:20 “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당” — unchanged joint growing-text cap.
- G-97 “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨” — packed representation, explicit arithmetic and throughput check.
- 2026-12-27 02:4x “8비트 pw를 상한으로 두고” — retain eight-write FP8 PW and 8-bit ceiling.
- 2026-12-27 03:23 “우리 kv 탐색공간은 2 3 4 이지 않나” — preserve KV menu and 4-bit start.
- 2026-12-27 19:35 “state 는 head 단위면서 kv 는 헤드단위로 안하나?” — all width decisions remain individual.
- 2026-12-28 01:15 “최근 128토큰으로 고려해서 제안해봐” — unchanged exact window.
- 2026-12-28 08:57 “휴리스틱은 좀 치우고” — derive coefficients and storage savings algebraically.
- 2026-12-28 21:44 “정답률을 직접 사용하는방법이잖아” — no labels in allocation.
- 2026-12-28 21:48 “토큰 로짓 등 모든 걸 고려해서” — downstream logits and generated content verify the mechanism.
- 2026-12-29 15:2x “망각이 긴 출력 태스크에서 의미가 있으면 고려해도 됨” — conditional permission supersedes blanket exclusion. General benefit remains unshown, so omit added forgetting.
- 2026-12-29 17:00 “더 나은 점수, 방법, 해결책을 찾는게 목표” — require improvement against X itself.
- 2026-12-29 17:0x “GGAPW 4/6 + PMKVQ랑도 재고있지?” — retain these benchmark comparisons.
- 2026-12-29 23:41 “토큰 단위는 지금 규려할게 아니라니까” — no positional allocation.
- 2026-12-30 05:43 “그냥 pruning으로 느껴지는데” — retain every state dimension.
- 2026-12-30 05:47 “이전 score 관련 실험들과 관련 연구들을 참고해서 근본적인 gap, solution 에 대한 프로세스 밟아봐” — use steps 242, 294 and 296, published controls and a prospective falsifier.
- 2026-12-30 05:47 “배분 전체 점수가 효과가 있나? 그럼뭐 예측기를 쓰면 되는데” — step 294's failed prospective predictor test leaves that condition unmet.