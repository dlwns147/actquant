**D1에는 행렬 모델을 도입할 수학적 이유가 있다.** 같은 크기의 상태 오차라도 앞으로 읽히는 방향에 놓이면 비용이 크고, 덮어쓰기로 지워지거나 이후 쿼리가 보지 않는 방향에 놓이면 비용이 0일 수 있다. 이 차이를 이용하면 head별 비트 폭에 더해 **head별로 보존할 상태의 차원**을 선택할 수 있다. 첫 후보는 이 차원이 실제로 줄어드는지 판정하는 모델이다.

### 후보 1. 미래 readout을 보존하는 head별 key rank

**현재 빈틈.** GGA는 기준 궤적을 따라 key 선택적 덮어쓰기를 adjoint에 반영하고, 그 결과를 head·폭당 가격으로 축약한다. 기존 Gramian 논문도 방향별 전달을 유도한 뒤 대각 가중치로 폭을 배분한다. SinkState는 상태의 특이값을 기준으로 압축하고, Plane은 공통 value 기저와 적응형 잔차를 유지하면서 모든 key 채널을 남긴다. D1에 남은 질문은 **현재 상태에서 큰 방향과 미래 read에 필요한 방향이 다를 때, 필요한 key 방향만 저장해도 되는가**이다. [GGA §2](https://arxiv.org/html/2610.39931v1) · [Low-Bit Recurrent States §2](https://arxiv.org/html/2609.30950v1) · [SinkState §§2–4](https://arxiv.org/html/2611.14246v1) · [Plane §§1–3](https://arxiv.org/html/2612.02307v1)

**정확히 성립하는 부분.** 고정된 GDN 입력에서 \(s\)번째 저장 직후의 상태 오차를 \(E\), 이후 전이를 \(\Phi(t,s)=A_t\cdots A_{s+1}\)라 하자. \(O_s\)의 각 행을 \(q_t^\top\Phi(t,s)\)로 두면, 다음 저장 전까지 이 오차가 만드는 readout 제곱오차는 정확히

\[
\|O_s E\|_F^2=\operatorname{tr}(E^\top G_sE),
\qquad G_s=O_s^\top O_s .
\]

이 식에는 반올림 독립성 가정이 없다. 예를 들어 \(G_s=\operatorname{diag}(0,1)\), \(S_s=\operatorname{diag}(2,1)\)이면 rank 1 상태 SVD는 첫 방향을 남겨 미래 readout 오차 1을 만든다. 둘째 방향을 남기면 같은 rank에서 오차가 0이다. 저장 방식별 실제 잔차를 \(E_A,E_B\)에 넣으면 해당 구간의 순서도 정확히 결정된다. [Gated Delta Networks §3.1](https://arxiv.org/html/2412.06464v3) · [Low-Bit Recurrent States §2](https://arxiv.org/html/2609.30950v1)

**배포 전에 고를 수 있는 기저.** 학습용 비벤치 trace에서 저장 경계의 상태 모멘트 \(R=\mathbb E[SS^\top]\)와 다음 구간의 \(\bar G=\mathbb E[G_s]\)를 head별로 추정한다. 과거 상태와 미래 연산자를 독립적으로 짝짓는 기준 분포에서 rank \(r\) 선형 복원의 최적해는 닫힌형이다. \(V_r\)를 \(\bar G^{1/2}R^{1/2}\)의 상위 \(r\)개 우특이벡터로 두면, \(R\succ0\)인 경우

\[
P_r=R^{1/2}V_rV_r^\top R^{-1/2},\qquad
\min_{\operatorname{rank}P\le r}\mathbb E_{\rm prod}\|O(I-P)S\|_F^2
=\sum_{i>r}\sigma_i^2(\bar G^{1/2}R^{1/2}).
\]

증명은 목적함수를 \(\|\bar G^{1/2}(I-P)R^{1/2}\|_F^2\)로 바꾸고 최적 rank-\(r\) 근사를 적용하면 된다. 특이한 \(R\)에서는 관측된 지지공간으로 제한한다. 이 꼬리합은 **선형 저장 차원에 대한 기준값**이다. 실제 연속 trace에서는 과거 상태와 미래 읽기가 결합되므로 실제 \((S_s,G_s)\) 쌍에서 직접 판정한다. 각 요청에서 미래 쿼리를 미리 볼 필요는 없다. [Balanced Truncation of Linear Time-Varying Systems, §§III–VI](https://lucris.lub.lu.se/ws/portalfiles/portal/4812893/625601.pdf#page=13)

**반복 저장까지 검증하는 방법.** 16토큰 경계에서 \(P_r=UL\)의 계수 \(Z=LS\)만 저장한다. 구간 안에서는 \(A_tX+W_t=a_tX+k_tw_t^\top\) 꼴을 이용해, 기존 기저와 최대 16개 rank-one 항으로 해당 상태의 GDN 갱신을 표현한다. 비트 폭은 \(Z\)의 저장 형식에 적용한다. 구간 전이를 \(X\mapsto B_jX+D_j\)라 하면, 압축 상태와 참조 상태의 경계 오차는

\[
E_{j+1}=P_rB_j E_j+(P_r-I)S_{j+1}+U\eta_j
\]

를 만족한다. \(\eta_j\)는 실제 계수 저장 오차다. 이 식으로 단일 경계에서 유리했던 기저가 반복 투영에서 오차를 증폭하는지 점검할 수 있다. 증명 검토에서는 \(LU=I_r\), \(R\)의 유효 지지공간, 기저의 조건수, 실제 경계 전이 곱의 증폭, 부동소수점 오차를 확인한다. 고정 입력에서의 이 결과는 자유 생성 정확도까지 보장하지 않는다.

**D1 결정.** 먼저 W4·K3 고정, head 단위, stride 16에서 같은 저장 예산의 세 선택지인 계수 rank·폭, 상태 SVD, 기존 GGA 가격 기반 폭 배분을 비교한다. Plane도 같은 예산에서 실행 가능하면 구조적 비교군에 포함한다. 검증 trace에서 반복 저장 후 readout 오차가 가장 강한 비교군보다 작으면 D1에 rank를 새 배분 변수로 넣는다. 비교군이 이기면 현재 폭 배분을 유지한다. 수학적 판정이 통과한 경우에만 같은 **실측** peak memory에서 Suite v1 정확도를 비교한다.

기록상 E‑0139는 8개 고정 입력 trace에서 로컬 가격이 130–270배 달라지고 층 6–11의 상위 head 집합이 28–33% 바뀌었음을 보여준다. signed one-step residual도 시간 방향으로 합산됐으므로 그 비율로 독립 오차 가정의 실패 크기나 원인을 추정할 수 없다. p73의 같은 바이트 배치 차이 \(+17.9\pm2.2\)점은 배치가 중요하다는 증거이며, rank 압축의 효과 크기로 사용하지 않았다. E‑0139 원시 배열, 배포 bf16 경로의 동등성, 제안한 표현의 packed peak와 처리량은 독립 확인하지 못했다. 아래 표본 수와 실행 예산은 제안값이다. [E‑0139 p1](/login2-data/leesangjun/SJ/actquant/rloop/scouts/261218-0115-req-yYwk/pk/e139_p1.md) · [덮어쓰기 분석](/login2-data/leesangjun/SJ/actquant/rloop/scouts/261218-0115-req-yYwk/pk/note_overwrite.md) · [p73](/login2-data/leesangjun/SJ/actquant/rloop/scouts/261218-0115-req-yYwk/pk/p73.md)

```gaps
gaps:
- title: "GDN state allocation by future-observable key rank"
  root_question: "Can a causal GDN checkpoint preserve future reads more accurately per byte by storing fewer key directions at higher precision?"
  contribution: "Finite-horizon observability gives a closed-form reference rank curve and an exact repeated-store error recurrence, enabling D1 to allocate both rank and bit width per head if the advantage transfers to matched-byte replay."
  source_type: "bridge"
  source: "2412.06464 §3.1 supplies the directional GDN transition. 2609.30950 §2 supplies the observability comparison and its noise assumptions. Sandberg–Rantzer §§III–VI supplies the reachability/observability precedent. 2611.14246 §§2–4 supplies the state-SVD rival, 2612.02307 §§1–3 the readout-calibrated value-basis rival, and 2610.39931 §2 the published width-allocation rival. Without E-0139 p1 and note_overwrite §§3–4 the case against inferring a low-bit mechanism from replay prices alone would be weaker. Without p73 and cak1 review 2 the operating-point motivation and the scope of the current ranking guarantee would be weaker."
  thesis: "D1 math, state only first, with G-77's broader compression scope."
  hypothesis: "Under fixed GDN inputs a boundary residual E costs exactly ||O E||_F² before the next store. Under the product reference distribution truncated SVD of Gbar^(1/2) R^(1/2) yields the optimal linear rank curve. The empirical hypothesis is that the frozen key basis and its coefficient codec lower repeated-store readout error at equal bytes on naturally paired traces."
  rival: "Compare against equal-byte state-energy SVD with the same 16-token boundary schedule and the strongest eligible periodic state format selected on fit data from GGA-priced widths and structural controls, including Plane when feasible. A flat observed rank curve or oblique amplification can make a comparator win on the identical readout endpoint. Published tokenwise GGA+PW remains the deployment comparator at the later benchmark gate."
  estimand: "Mean paired difference, locked strongest eligible comparator minus candidate, in trace-level squared head-readout error normalized by that trace's reference readout energy over the same scored heads and tokens."
  poc: "First prove the single-cut identity, the rank optimum under the product law, and the repeated-store identity. Check support, conditioning, paired-versus-product transfer, projected transition products, and reference-versus-reference arithmetic. Then use 24 fresh non-benchmark prompts with one seed each, disjoint from basis fitting and arm selection. One common W4/K3 capture, all heads eligible individually, stride 16, no 2-bit base. Use the first complete replayable segment for the smoke and the same complete continuation for all locked arms. Pair by prompt. The proof uses 0 GPU-h. Replay planning envelope is 6 GPU-h on two L40S, up to 3 h running time after allocation, conditional on a smoke profile and queue time fitting the 4 h cycle."
  win_kill: "WIN if the lower endpoint of the paired 95% interval exceeds zero at matched accounted storage and the gain clears measured numerical error. Advance rank plus width to a matched packed-memory D1 contest. KILL if the upper endpoint is at or below zero, or no feasible nontrivial rank fits the common budget. Retain width-only D1 in either case. An interval spanning zero leaves the choice open. The local proof and replay come first because the benchmark cannot establish the rank mechanism and the replay cannot establish generation accuracy."
  secondary: "Report state-energy versus observable spectra, product-law versus naturally paired error, projected-transition amplification, and how much of the one-cut gain survives later stores."
  arithmetic: "Per head and sequence, BF16 coefficients cost 2*r*d_v bytes, one explicit 16-token buffer costs up to 32*(d_k+d_v) bytes, and BF16 encoder plus decoder cost 4*d_k*r/B amortized at batch B, before metadata and scratch. Charge the SVD arm for both factors, singular values, buffers and scratch, the width arm for codes, scales, pivots, queues and scratch, and Plane for shared and request-local factors and scratch. Verify actual peak before a serving claim. With 24 paired prompts the nominal t half-width is 0.422 times the paired sample SD; that SD and the actual replay time are unmeasured. No effect size is borrowed."
```

```searches
searches:
- {query: "Gated DeltaNet state quantization observability Gramian STEPQuant writeback adjoint GGA", where: "web search and arXiv full text", hits: ["arXiv:2412.06464", "arXiv:2609.30950", "arXiv:2609.38169", "arXiv:2610.39931"], open: "A directional transition or sensitivity does not establish a useful causal storage rank."}
- {query: "Gated DeltaNet key subspace recurrent state compression SinkState shared value basis; finite-horizon LTV balanced truncation reachability observability", where: "web search, arXiv full text, Lund University repository", hits: ["arXiv:2611.14246", "arXiv:2612.02307", "Sandberg–Rantzer 2004"], open: "Whether a frozen observable key basis beats state SVD, value-basis compression, or width allocation at the same recurrent storage and repeated-store endpoint."}
refs:
- {id: "arXiv:2412.06464", title: "Gated Delta Networks: Improving Mamba2 with Delta Rule", url: "https://arxiv.org/html/2412.06464v3", checked: "2026-12-18"}
- {id: "arXiv:2609.30950", title: "Low-Bit Recurrent States in Hybrid Language Models", url: "https://arxiv.org/html/2609.30950v1", checked: "2026-12-18"}
- {id: "arXiv:2609.38169", title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization", url: "https://arxiv.org/html/2609.38169", checked: "2026-12-18"}
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931v1", checked: "2026-12-18"}
- {id: "arXiv:2611.14246", title: "SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving", url: "https://arxiv.org/html/2611.14246v1", checked: "2026-12-18"}
- {id: "arXiv:2612.02307", title: "Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", url: "https://arxiv.org/html/2612.02307v1", checked: "2026-12-18"}
- {id: "Sandberg–Rantzer 2004", title: "Balanced Truncation of Linear Time-Varying Systems", url: "https://lucris.lub.lu.se/ws/portalfiles/portal/4812893/625601.pdf#page=13", checked: "2026-12-18"}
papers:
- {id: "arXiv:2412.06464", title: "Gated Delta Networks: Improving Mamba2 with Delta Rule", date: "2024-12", result: "Scalar forgetting and rank-one key-selective erasure coexist in the GDN update.", assumption: "Recorded gates and normalized keys for the conditional recurrence.", endpoint: "Architectural recurrence and retrieval experiments.", open: "Rank required for recurrent-state storage.", contradicts: ""}
- {id: "arXiv:2609.30950", title: "Low-Bit Recurrent States in Hybrid Language Models", date: "2026-09", result: "Observability gives diagonal allocation weights under a stationary noise model.", assumption: "Conditionally centered noise uncorrelated across rows and write-backs.", endpoint: "Readout MSE and decoding NLL.", open: "Causal key-rank allocation under deterministic repeated compression.", contradicts: ""}
- {id: "arXiv:2609.38169", title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization", date: "2026-09", result: "GDN head allocation combines distortion with a gate-only lifetime weight.", assumption: "Mean log retention approximates the product of future gates for the lifetime score.", endpoint: "State bit allocation and downstream quality.", open: "Equal-norm residuals with unequal future observability.", contradicts: ""}
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", date: "2026-10", result: "Reference writeback adjoints score widths; the PW queue protects recent contributions.", assumption: "Calibration follows recorded recurrent inputs for the head adjoint.", endpoint: "Reasoning accuracy and generation length.", open: "Whether an alternative state dimension outperforms width allocation at equal peak memory.", contradicts: ""}
- {id: "arXiv:2611.14246", title: "SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving", date: "2026-11", result: "State singular directions support adaptive low-rank serving with buffered updates.", assumption: "Concentration and relative stability of the dominant subspaces.", endpoint: "Memory, decode throughput, and task quality.", open: "When low state-energy modes dominate future conditional reads.", contradicts: ""}
- {id: "arXiv:2612.02307", title: "Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", date: "2026-12", result: "A common readout-calibrated value basis supports a closed projected update and an adaptive complement.", assumption: "Exact closure for identical inputs, exact arithmetic and matched initialization.", endpoint: "Storage, throughput, RULER and LongBench.", open: "Removing key dimensions according to future reads of stored history.", contradicts: ""}
- {id: "Sandberg–Rantzer 2004", title: "Balanced Truncation of Linear Time-Varying Systems", date: "2004-06", result: "Time-varying reachability and observability give model-order reduction bounds.", assumption: "Specified linear dynamics and Lyapunov inequalities.", endpoint: "Input–output error bounds.", open: "Application to a data-dependent GDN with deterministic compressed storage.", contradicts: ""}
```