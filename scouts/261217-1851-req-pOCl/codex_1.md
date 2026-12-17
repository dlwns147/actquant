G-80에 맞춰 단기 목표를 두 개로 잡았습니다. **State는 16K 안에 풀이를 끝내고 정답을 낼 확률**, **KV는 긴 입력에서 정답과 경쟁 답안의 순위가 뒤집힐 확률**로 mixed-precision 계획을 평가합니다. 두 실험 모두 Qwen3.5-4B AWQ W4에서 한쪽 메모리만 바꿉니다. Joint split은 각 축에서 독립적으로 이긴 모델을 얻은 뒤 검증합니다.

## 1. State — 풀이 종료 시점의 상태에서 정답 확률을 추정

**기존 최선과 gap.** 같은 codec에서 비교할 가장 강한 공개 모델은 GGA+PW입니다. GGA의 Eq. 8은 writeback gradient와 snapshot 양자화 residual을 좌표별로 곱해 제곱합니다. 실제 4B 결과에서 거의 같은 state 바이트로 STEP+PW의 63.67% 대비 69.83%를 냈습니다. *Preserving Updates*는 크기가 작은 write의 소실과 방향 반전이 여러 스텝에 걸쳐 누적되고, 단일 스텝 오차가 커져도 방향을 보존하면 품질이 좋아질 수 있음을 보였습니다. 프로젝트에서는 E-0139의 exact replay 가격이 one-step 가격의 0.4–0.7%였고, 7–9 MB에서는 Eq. 8 배분이 여전히 강합니다. 남은 질문은 **실제 저비트 state로 진행한 풀이가 정답을 낼 수 있는 상태에 도달했는지**입니다. [GGA+PW, §4.2 및 Table 7](https://arxiv.org/html/2610.39931v1) · [Preserving Updates, §3](https://arxiv.org/html/2610.15709v1) · [E-0139 p1](/SSD/actquant_rloop/work/rloop/scouts/261217-1851-req-pOCl/pk/E-0139_report.md:5) · [7–9 MB 비교](/SSD/actquant_rloop/work/rloop/scouts/261217-1851-req-pOCl/pk/observations.md:182)

**모델.** KV를 BF16으로 고정합니다. State 계획 \(b\)의 실제 GGA+PW codec으로 자유 생성하고, 자연스럽게 thinking을 닫는 토큰을 소비한 직후의 실행 상태를 \(X_\tau^b\)라 둡니다. \(V^\uparrow(X_\tau^b,H-\tau)\)는 그 시점에 **현재 저장된 historical state를 FP32로 복호화하고 이후 historical writeback만 FP32로 실행했을 때** 남은 토큰 예산 내 정답 확률입니다. 복호화는 소실된 비트를 복구하지 않습니다. PW queue와 convolution state, KV, 텍스트 이력, sampler는 그대로 이어받습니다. 이 개입으로 풀이 중에 이미 생긴 손상과 답안 작성 중에 새로 생기는 저비트 writeback의 효과를 구분할 수 있습니다.

\[
S_b^\uparrow=\mathbb E\!\left[V^\uparrow(X_\tau^b,H-\tau)\right],
\qquad H=16{,}384.
\]

자연스러운 thinking 종료보다 먼저 EOS나 cap에 도달하면 해당 실행의 `finalize87` 점수를 그대로 씁니다. 강제 종료 토큰을 넣지 않습니다. 같은 checkpoint에서 원래 폭을 유지하는 suffix와 FP32로 전환한 suffix를 짝지으면, 실제 계획 정답률 \(A_b\)와의 차이는 다음을 만족합니다.

\[
|A_b-S_b^\uparrow|
\le \epsilon_b
=\Pr\!\left(R_b\ne R_b^\uparrow\right).
\]

두 suffix의 점수 차 절댓값이 이진 불일치 지시변수와 같다는 데서 나옵니다. 따라서 \(S_a^\uparrow-S_b^\uparrow>\epsilon_a+\epsilon_b\)이면 \(A_a>A_b\)입니다. 표본에서는 동시 신뢰한계로 같은 조건을 검사합니다. FP32 suffix의 랭킹이 인증되지 않거나 suffix 전환 자체가 순위를 바꾸면 이 모델의 핵심 가정이 기각됩니다. *Conserved Verdicts, Drifting Commitments*도 이어서 생성한 경우와 강제로 멈춘 경우의 정답 확률을 구분합니다. 여기서는 **자연스럽게 정해진 같은 종료 지점에서 state writeback만 바꾸고**, 원래 계획의 정답률에 대한 오차를 직접 제한합니다. [Conserved Verdicts, Drifting Commitments](https://arxiv.org/abs/2611.21946)

**첫 판정.** State cliff에 가까운 **약 9 MB 한 점**에서 head-group 폭 \(\{2,3,4,6,8\}\), PW와 실측 peak를 맞춥니다. 공개 GGA+PW 배분, 프로젝트 Eq. 8 배분, 모델 점수로 고른 배분을 비교합니다. 개발에서는 독립 생성한 MATH 형식 문항 128개와 사전 고정한 최대 네 계획으로 충분한 순위 차가 있는지 먼저 봅니다. 같은 후보와 GPU 시간으로 실제 저비트 suffix를 완주하는 직접 선택기도 둡니다. 새 MATH 400문항에서는 잠근 계획들을 **끝까지 원래 저비트 폭으로** 실행합니다. 두 배분 기준 각각에 대해 동시 95% 하한이 0보다 크고, 직접 선택기보다 낮은 정확도를 보이지 않을 때만 후속 채택 시험으로 넘깁니다. `cak1`의 공통 접두사 비용, `lht1`의 장기 전파, `nsm1`의 replay covariance 중 어느 것도 이 **계획별 생성 경로에서의 종료 후 정답 확률**을 직접 계산하지 않습니다.

## 2. KV — 정답과 경쟁 답안 방향으로 투영한 유한 softmax 변화

**기존 최선과 gap.** 12월 14일 DEFECT는 query-weighted RoPE-pair distortion으로 폭을 배분합니다. OptR은 이미 \(W_O\) 이후 attention-output 오차를 최적화하며, *Local Affine Quantization*은 공통 key offset이 softmax에서 소거돼도 반올림이 위치별 상대-logit 오차를 만들 수 있음을 분석합니다. KVTuner는 layer별 K/V 폭을 고르는 직접 비교 대상입니다. 따라서 query weighting, softmax 반영, post-\(W_O\) 오차만으로는 새 모델이 되기 어렵습니다. 남은 질문은 **정답을 바꾸는 방향의 오차가 전체 attention-output 오차보다 배분을 잘 고르는가**입니다. [DEFECT, Appendix A](https://arxiv.org/html/2612.22714v1) · [OptR](https://arxiv.org/abs/2608.02691) · [Local Affine Quantization](https://arxiv.org/html/2612.03029v1) · [KVTuner](https://arxiv.org/html/2502.04420)

**모델.** State는 FP32로 고정합니다. 16K 검색 문제에서 정답 \(y\)와 문서에 실제로 등장하는 경쟁 답안 \(c\)를 정의합니다. 개발 문항은 답안 후보가 각각 한 토큰인 형식으로 생성합니다. 이때 기준 margin은 \(M_c=z_y-z_c\)입니다. 한 attention head에서 \(s_j=q^\top k_j/\sqrt d\), \(p=\operatorname{softmax}(s)\), \(\delta_j=q^\top(\hat k_j-k_j)/\sqrt d\)이면 양자화된 출력은 다음과 같습니다.

\[
\hat o_b=
\frac{\sum_j p_j e^{\delta_j}\hat v_j}
     {\sum_j p_j e^{\delta_j}}.
\]

이 식은 고정 query에서 **실제 codec이 만든 K/V를 동시에** 넣은 정확한 출력입니다. 각 layer의 실제 gate와 \(W_O\)를 적용한 출력 변화 전체를 \(e_b\)라 하고, 기준 경로에서 각 답안 margin에 대한 Jacobian을 \(J_c\)라 둡니다. 계획 점수는

\[
C_{\mathrm{KV}}(b)=
\Pr\!\left[\min_{c\ne y}\{M_c+J_c e_b\}\le0\right].
\]

즉, 어떤 경쟁 답안이든 정답을 추월할 위험입니다. 같은 크기의 출력 오차라도 \(J_c\)와 반대 방향이면 margin을 깎고, 직교하면 1차 효과는 0입니다. **두 모델이 같은 계획을 고르는 경우보다, distortion 모델은 A를 고르고 margin 모델은 B를 고르는 경우**에 이 예측을 먼저 시험합니다.

**증명과 가정 검사.** 위 attention 식은 softmax 정규화에서 바로 나옵니다. 고정 reference 경로에 동시 출력 개입을 가한 downstream 함수를 \(F_c\)라 하면, 구간 Hessian 상한 \(L_c\) 하에서 \(F_c(e_b)-M_c-J_c e_b\)의 절댓값은 \(L_c\|e_b\|^2/2\) 이하입니다. 실제 online cache에서는 quantized prefill과 후속 query도 바뀝니다. 이 차이는 개발 데이터의 **native cache whole-plan forward**에서 따로 측정합니다. 둘을 포함한 오차 때문에 순위 예측의 부호가 유지되지 않으면 해당 비교를 인증하지 않습니다. 국소 attention 항등식만으로 online 계획의 순위가 따라오지는 않습니다. 답안 margin 연구는 weight 양자화의 first-token decision flip에서 이미 성립하는 부분을 보여줍니다. 여기서 새로 검증할 부분은 **실제 cache의 K/V 폭 교환을 같은 바이트의 최종 검색 정확도로 연결하는 것**입니다. [Which Decisions Low-Bit Quantization Breaks, and How to Predict Them](https://arxiv.org/abs/2608.06564)

**첫 판정.** 16K, batch 1, KIVI g128, layer별 K와 V 폭 \(\{2,3,4\}\)에서 메타데이터와 BF16 window를 포함해 실측 peak를 맞춥니다. 독립 생성한 검색 개발 문항 128개에서 최대 네 계획을 사용합니다. 동일 후보, codec, calibration GPU 시간으로 **제안 점수**, **KVTuner layerwise 민감도**, **post-\(W_O\) 출력오차 점수**를 비교합니다. DEFECT 원본은 RoPE-pair codebook과 별도 packed layout을 쓰므로, 그 query-weighted 점수의 g128 이식은 modeling 비교입니다. 원본 시스템 결과로 해석하지 않습니다. 잠근 계획은 별도로 생성한 RULER-hard 16K 문항 400개에서 원래 문자열 scorer로 평가합니다. 개발용 단일 토큰 답안 제약은 verdict에 적용하지 않습니다. 두 주요 기준 각각에 동시 95% 하한이 0보다 클 때만 KV 모델을 채택 후보로 올립니다.

두 제안의 GPU 비용은 계획치입니다. 접근 가능한 기록에서 packed peak 적격 계획, state 전환의 codec 동치성, KV 경로의 순위 인증 오차, 실행 처리량을 검증하지 못했습니다. 문헌 검색은 12월 18일까지를 질의 범위로 잡았으며, 실제 확인일은 **2026-12-17 UTC**입니다.

```gaps
gaps:
- title: "State precision cost from answer recoverability at natural thinking closure"
  root_question: "At equal recurrent-state bytes, does the probability of producing a correct answer from the state reached by natural thinking closure rank low-bit plans better than snapshot gradient costs?"
  contribution: "Hybrid reasoning deployments can select head-group widths using the answer recoverability of the state actually produced by quantized reasoning, with a measured bound on errors caused by subsequent writebacks."
  source_type: "bridge"
  source: "GGA+PW arXiv:2610.39931 Eq. 8 and Table 7 define the strongest same-codec published rival. arXiv:2610.15709 §3 identifies directionally coherent write errors. E-0139 p1 line 5 bounds the local replay scale. observations.md lines 182–183 and 218 establish the strong Eq. 8 comparator and the proxy inversion. arXiv:2611.21946 distinguishes stopped-answer probability from the eventual verdict. Removing the first sources weakens the rival, and removing the last leaves the nearest task-level antecedent unaccounted for."
  thesis: "G-80 state modeling, fixed BF16 KV and fixed W4."
  hypothesis: "Use the naturally reached codec checkpoint after thinking closure and average its correct-answer probability with historical writeback restored to FP32 for the remaining cap. Decode the stored payload and preserve live PW and convolution state. Absorbed trajectories keep their actual score. For each plan, absolute score bias is bounded by the coupled terminal score discordance between original and restored suffixes. Predict that this error is small enough to certify an observed ranking reversal against Eq. 8."
  rival: "Published GGA+PW and the local Eq. 8 allocator at identical state bytes, codec and width menu. Also compare direct always-quantized rollout selection at the same measured calibration GPU cost. The rival wins if the score certificate fails, deployment accuracy favors Eq. 8, or direct selection yields greater held-out accuracy."
  estimand: "Paired difference in deployed all-low-bit finalize87 accuracy between the locked state-model selection and its strongest eligible comparator at the common measured peak."
  poc: "Prove the discordance bound for bounded terminal rewards, including natural EOS and cap before closure. Check state decode, queue preservation, token boundary and a sham fork. At approximately 9 MB, evaluate up to four prespecified candidates on 128 generated development prompts for oracle and rank-certificate checks. Lock selections before 400 fresh MATH prompts at cap 16,384. Score finalize87. Use same-type A100 or H200 devices. Allow 32 GPU-h and a four-hour cycle conditional on throughput and dispatch."
  win_kill: "Advance only when the development rank is certified and the locked pick beats both GGA+PW and local Eq. 8 with simultaneous 95% lower bounds above zero, with direct selection achieving no higher observed accuracy at matched calibration cost. Otherwise keep Eq. 8 or direct selection according to the held-out result."
  secondary: "Thinking closure probability, caps, correctness discordance after state writeback restoration, and how much answer variation remains conditional on a fixed checkpoint."
  arithmetic: "Four development plans times 128 times 16,384 is 8.39M maximum decode evaluations for primary branches. One shadow suffix per run adds at most another 8.39M. Three distinct verdict plans times 400 times 16,384 is 19.66M. Combined bound 36.44M evaluations is 16.9 GPU-h at an assumed 600 effective evaluations/s, before overhead or any distinct fourth direct-selection verdict pick. The 32 GPU-h envelope includes these costs subject to smoke timing. Paired 95% half-width at 400 is about 4.9 pp for a planning discordance of 25%, before multiplicity adjustment; no borrowed effect size."
- title: "KV precision cost from signed task margins under exact attention reweighting"
  root_question: "Does the signed displacement of answer margins under KV quantization select a better layerwise K/V precision plan than query-weighted distortion or attention-output reconstruction?"
  contribution: "Long-context deployments can allocate KV bits to preserve answer identity at the same peak even when that increases undirected cache or attention-output distortion."
  source_type: "lit-open"
  source: "arXiv:2612.22714 Appendix A establishes query-weighted distortion and its granularity; arXiv:2608.02691 gives a post-W_O comparator; arXiv:2612.03029 treats position-dependent relative logit errors; arXiv:2502.04420 supplies the same-decision-unit published allocator; arXiv:2608.06564 supplies the nearest task-margin model under weight quantization. Removing these sources would obscure which parts of the mechanism are already established."
  thesis: "G-80 KV modeling, fixed FP32 state and fixed W4."
  hypothesis: "Compute simultaneous finite K/V output changes via the exact exponential tilt of baseline softmax probabilities. Project stacked gated output changes in directions of correct-versus-competitor logit margin gradients. Rank whole plans by predicted answer-margin sign crossing. Test the distinct prediction on legal matched-byte exchanges where KVTuner or output reconstruction picks the opposite plan."
  rival: "KVTuner with matched layerwise K/V choices and a codec-matched post-W_O reconstruction score motivated by OptR. Match candidate menu, calibration GPU budget and measured runtime cap. The rival can win if live-query drift erases the signed prediction or if the margin pick loses on the string-match endpoint."
  estimand: "Paired RULER-hard 16K accuracy difference between the locked signed-margin selection and its strongest eligible published-modeling comparator at the common measured peak."
  poc: "Derive the finite fixed-query identity and verify gate/W_O and multi-query-head semantics. Bound downstream Taylor error locally and verify total live-cache residual on separate generated development inputs. Use 128 calibration prompts, up to four plans, and 400 independent fresh RULER-hard 16K prompts with the original free-response scorer. Compare three locked selections, or replay an identical selection once. Use same-type A100 or H200 devices. Allow 12 GPU-h and a four-hour cycle conditional on throughput and dispatch."
  win_kill: "Advance only if the development comparison has residual-certified ranking disagreement and the locked pick beats both main comparators with simultaneous 95% lower bounds above zero. Otherwise retain the existing selector with the stronger held-out result. Compare native DEFECT only after a working comparable packed port is available."
  secondary: "Fraction of answer-margin sign changes correctly predicted, approximation error from live query drift, and cases where output distortion and signed margin disagree."
  arithmetic: "Each verdict plan needs about 6.55M input tokens at 400 x 16,384; three need 19.66M plus answer decoding. Four 128-prompt development forwards add 8.39M input tokens before backwards, repeated score passes and probes. 28.05M input tokens at an assumed 5,000 effective prefill tokens/s is about 1.56 GPU-h for those forwards; the 12 GPU-h envelope includes other passes and overhead subject to smoke timing. At 25% planning discordance, paired 95% half-width is about 4.9 pp before multiplicity adjustment. No borrowed effect size."
```

```searches
searches:
- {query: "December 2026 Gated DeltaNet mixed precision recurrent state GGA PACE Plane coherent lost updates", where: "Web / arXiv", hits: ["arXiv:2610.39931", "arXiv:2610.15709", "arXiv:2610.29545", "arXiv:2612.02307"], open: "Ranking actual same-codec width plans by terminal answer recovery."}
- {query: "December 2026 mixed precision KV query distortion output rotation Local Affine KVTuner", where: "Web / arXiv", hits: ["arXiv:2612.22714", "arXiv:2612.03029", "arXiv:2608.02691", "arXiv:2502.04420"], open: "Signed answer-margin costs under online cache updates and matched runtime peak."}
- {query: "reasoning stopped answer versus final verdict and quantization decision margins", where: "Web / arXiv", hits: ["arXiv:2611.21946", "arXiv:2608.06564"], open: "Whether the endpoint models transport to width selection for the two runtime memories."}
refs:
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931v1", checked: "2026-12-17"}
- {id: "arXiv:2610.15709", title: "Preserving Updates in Low-Bit Recurrent State Quantization", url: "https://arxiv.org/html/2610.15709v1", checked: "2026-12-17"}
- {id: "arXiv:2611.21946", title: "Conserved Verdicts, Drifting Commitments: Identifying Harmful Overthinking", url: "https://arxiv.org/abs/2611.21946", checked: "2026-12-17"}
- {id: "arXiv:2612.22714", title: "DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving", url: "https://arxiv.org/html/2612.22714v1", checked: "2026-12-17"}
- {id: "arXiv:2612.03029", title: "Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error", url: "https://arxiv.org/html/2612.03029v1", checked: "2026-12-17"}
- {id: "arXiv:2608.02691", title: "Output-Aware Rotation for INT2 KV-Cache Quantization", url: "https://arxiv.org/abs/2608.02691", checked: "2026-12-17"}
- {id: "arXiv:2502.04420", title: "KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference", url: "https://arxiv.org/html/2502.04420", checked: "2026-12-17"}
- {id: "arXiv:2608.06564", title: "Which Decisions Low-Bit Quantization Breaks, and How to Predict Them", url: "https://arxiv.org/abs/2608.06564", checked: "2026-12-17"}
papers:
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", date: "2026-10", result: "Squared-gradient snapshot costs with PW improve 4B long-reasoning accuracy at similar state cost.", assumption: "Offline head calibration and fixed KV.", endpoint: "Reasoning macro and termination.", open: "Plan-level accuracy recoverability at natural closure.", contradicts: ""}
- {id: "arXiv:2610.15709", title: "Preserving Updates in Low-Bit Recurrent State Quantization", date: "2026-10", result: "Preserving update direction can improve quality despite higher one-step rounding error.", assumption: "LRB/BDR interventions with recurrent quantizers.", endpoint: "Language modeling and downstream tasks.", open: "Same-codec mixed-precision plan selection by answer recovery.", contradicts: "One-step rounding magnitude suffices."}
- {id: "arXiv:2611.21946", title: "Conserved Verdicts, Drifting Commitments: Identifying Harmful Overthinking", date: "2026-11", result: "Stopped-answer correctness and eventual correctness are distinct.", assumption: "Interventions on reasoning continuation.", endpoint: "Answer commitment and verdict.", open: "State-only writeback restoration at natural closure.", contradicts: ""}
- {id: "arXiv:2612.22714", title: "DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving", date: "2026-12", result: "Allocates RoPE-pair precision by query-weighted distortion with a corresponding packed decoder.", assumption: "Pair codebooks and protected dense regions.", endpoint: "KV storage, retrieval and reasoning.", open: "Superiority of task-margin ranking with the codec held fixed.", contradicts: ""}
- {id: "arXiv:2612.03029", title: "Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error", date: "2026-12", result: "Local affine rounding can convert common key offsets into position-dependent relative-logit errors.", assumption: "Local affine formats.", endpoint: "Attention and prediction error.", open: "Answer-identity ranking of mixed-width plans on a hybrid.", contradicts: ""}
- {id: "arXiv:2608.02691", title: "Output-Aware Rotation for INT2 KV-Cache Quantization", date: "2026-08", result: "Optimizes post-W_O reconstruction through the quantized attention path.", assumption: "Learned rotations for INT2.", endpoint: "Reasoning, coding and retrieval.", open: "Signed task-direction objective at fixed codec.", contradicts: ""}
- {id: "arXiv:2502.04420", title: "KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference", date: "2025-02", result: "Offline sensitivity-based search of layerwise K/V precision pairs.", assumption: "Offline calibration with fixed weights.", endpoint: "KV efficiency and task quality.", open: "Answer-contrast modeling under online hybrid cache dynamics.", contradicts: ""}
- {id: "arXiv:2608.06564", title: "Which Decisions Low-Bit Quantization Breaks, and How to Predict Them", date: "2026-08", result: "Margins predict certain first-token decision flips under weight quantization.", assumption: "Finite decision sets and low-bit weight formats.", endpoint: "Decision flip rates.", open: "KV width ranking and transfer to free-response retrieval.", contradicts: ""}
```