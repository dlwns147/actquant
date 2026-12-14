## 게이트 판정: K1·K2 모두 REJECT

두 후보 모두 REJECT입니다. 다만 다음 단계는 서로 다릅니다.
- **K1**: 질문의 가치는 moderate이고, 제 반론은 모두 실험 설계에 관한 것입니다. 그래서 아래 `design`에 적은 첫 테스트로 넘어갑니다.
- **K2**: 가치를 incremental로 봤고, 헤드룸 관문에 설계 결함도 있습니다. 작성자에게 수정 요청으로 돌아갑니다.

### K1: 서빙 중 running state 압축 vs StateTier fp32 / 일반 fp16
- **전제 점검.** 기록상 전제가 무너지지는 않습니다.
  - E-0100에서 bf16 state는 .542로 fp32(.780)보다 크게 떨어졌습니다. StateTier에서 fp16은 −2.1이었습니다. 그래서 16비트 형식 선택 자체가 중요하고, R16은 실제로 경쟁력 있는 대안입니다.
  - "running state는 압축하지 않는다"(StateTier 규칙)를 어떤 압축 코덱과 비교해 확인한 결과는 문헌에 없습니다. 오늘(12-15) 기록된 검색과 제가 한 추가 검색 모두 그렇습니다.
- **판정을 가르는 결함은 정밀도입니다.**
  - 1,200행 기준 paired SE는 약 1.2(E-0121의 2.2/360행에서 환산)이고, 95% 반폭은 약 2.36입니다.
  - 비열등 마진 −2를 통과하려면 관측 차이가 +0.36 이상이어야 합니다.
  - J와 R32가 실제로 같아도 통과 확률은 약 38%입니다. 개발셋 추정(−1.1)이 참이면 약 11%이고, 8–16K 구간 조건까지 더하면 더 낮아집니다.
  - 결국 가장 가능성 높은 결과는 "inconclusive → no ship"이고, 이는 KILL과 같은 행동으로 이어집니다. 즉 결과가 어떻게 나와도 결정이 바뀌지 않는 설계(cannot-fail)입니다.
  - 고치는 법: 참 차이가 0일 때 검정력 80%를 얻으려면 SE ≤ 0.71, 즉 팔당 약 3,400 paired 행(문항 약 1,130개 × 3 seed)이 필요합니다. 비용은 팔당 약 16 GPU-h이고, 세 팔과 엔진 실행을 합쳐 약 51 GPU-h로 64 GPU-h 상한 안에 들어갑니다.
- **두 번째 결함.** 측정 엔진은 3.9–4.5K tok/s로 roofline에 한참 못 미칩니다. 따라서 "J/R32 ≤ 1.0 → KILL"은 우리 커널이 느리다는 사실만 퇴출할 뿐, "running state를 압축할 것인가"라는 선택지 자체를 퇴출하지 못합니다.

### K2: state 코덱을 알면 KV 그룹 보호 선택이 좋아지는가
- **헤드룸 관문이 실패할 수 없습니다.**
  - A와 B는 강등 이후 생성이 갈라지므로, 선택 자체가 무의미해도 사후 best-of-2는 표본 잡음만으로 부풀려집니다.
  - 불일치율 0.17이면 실제 효과가 0이어도 약 +8.5점의 "헤드룸"이 나옵니다. 따라서 "상한 < 3이면 퇴출" 조건은 발동할 수 없습니다.
- **가치가 낮습니다.**
  - 결정 대상은 state 일정이 고정된 상태에서, 한 시점의 같은 비용 KV 강등 두 개 중 하나를 고르는 일입니다. 선택기에 코덱 정보 한 개를 입력으로 추가하는 수준입니다.
  - 가장 가까운 내부 근거인 E-0117은 순위 불일치는 잦았지만 teacher-forced regret이 매우 작았습니다. 즉 이 선택은 국소적으로 거의 영향이 없습니다.

```gate
gate:
- {id: "K1", verdict: REJECT, class: moderate, pattern: "cannot-fail", parent: "E-0121 p1d (probe, unreviewed); E-0100 (hold)", missing: "", searched: "2026-12-15 searches.jsonl#1159 재사용 ('hybrid model serving throughput recurrent state compression ... accuracy-matched'); 2026-12-15 web: 'vLLM mamba_ssm_cache_dtype float16 float32 Qwen3.5 gated deltanet state dtype accuracy'", nearest: "arXiv:2612.07603 StateTier §4.1–4.2 + Fig. 2b (fp32 running state, fp16 −2.1, bf16 −11.1, low-bit −6~−7 on 9B MATH-500); arXiv:2608.30386 DASC (checkpoint 압축만, running state 아님); 내부 E-0121 p1d (S20 −1.1 vs fp32 @160MB, dev 360행), E-0100 (bf16 state .542 vs fp32 .780)", shown: "StateTier: 기존 저비트 코덱과 bf16을 running state에 쓰면 정확도 손실; fp16은 9B에서 −2.1. 내부: head-mixed S20은 비제약 cap에서 fp32 대비 −1.1(노이즈 내). 압축 running state의 정확도 맞춤 goodput 비교는 아무도 안 함", open: "Qwen3.5-4B 긴 출력 MATH, 공유 풀에서 head-mixed running-state 코덱이 fp32·fp16 running state 대비 비열등 정확도로 요청/GPU-초 ≥1.15× / ≥1.05×인가", reason: "정밀도: E-0121 행에서 환산한 paired SE 1.2(1,200행), 반폭 2.36 → 마진 −2 비열등은 관측 ≥+0.36일 때만 통과; 참 차이 0에서 검정력 0.38, 참 −1.1(p1d)에서 0.11, 8–16K 구간 조건 추가 시 더 낮음. 가장 그럴듯한 결과(inconclusive → no ship)가 KILL과 같은 행동이므로 결정 불가. 둘째, 엔진이 roofline보다 크게 낮아(E-0126 3.9–4.5K tok/s) J/R32 ≤1.0 KILL은 '압축 running state' 선택지가 아니라 우리 S20 커널을 퇴출함. 참고: 단일턴 closed-loop MATH에서 StateTier의 idle-slot 이득이 없으므로 R32는 사실상 'fp32 running state를 쓰는 공유 풀 할당기'(stock vLLM hybrid allocator)이며, 'StateTier를 이긴다'는 표현은 과장", contribution: "이기면: Qwen3.5-4B 긴 출력 추론에서 head-mixed running-state 코덱이 정확도 비열등으로 exact fp32 대비 ≥1.15×, fp16 대비 ≥1.05× goodput → 하이브리드 서빙 엔진은 메모리 압박 시 running state도 압축해야 한다(StateTier의 'run exact' 규칙 반박). 지면: 고정 비트 fp16이 비열등이면 fp16이 기본값, 코덱 불필요; J가 비열등이 아니면 'run exact' 규칙이 4B 긴 출력에서도 유지", repair: "(1) 비열등 검정을 참 차이 0에서 검정력 ≥0.8로: SE ≤0.71 → 팔당 ≈3,400 paired 행(새 MATH 문항 ≈1,130 × 3 seed; finalize87; dev 120 제외), 3팔 ≈48 GPU-h + 엔진 ≈3 GPU-h ≈51 GPU-h ≤64. 새 문항 재고를 먼저 확인. (2) 처리량 KILL은 J의 state-update 커널이 자기 roofline(메모리 대역폭)의 ≥60%일 때만 유효, 그 미만은 'engine-limited'로 표기하고 판정 보류. (3) R32를 'fp32 running state 공유 풀(StateTier/vLLM)'로 명명", accept_if: "", design: "First test (dev 단위, 약 5 GPU-h): (a) E-0121 dev 120×3에서 J(S20, E-0125 fast path)와 R16(fp16 state, PW queue 없음)을 cap 16,384로 생성, 기존 R32(K3-fp32 @160MB 비제약) 행과 paired 비교; (b) packed engine 마이크로벤치에서 3개 recipe의 step time을 batch 4종 × 평균 길이 3종으로 측정하고, state-update 커널 ms와 대역폭 대비 roofline 비율 기록; (c) slice-1 이산사건 공유 풀 스케줄러에 (a)의 길이 trace와 (b)의 step 모델을 넣어 J/R32, J/R16 goodput 모델링. 통제 팔: R32, R16. 진행: J−R32 점추정 ≥ −0.5, 모델 J/R32 ≥1.15, J/R16 ≥1.05 또는 R16−R32 ≤ −2 → repair (1)의 3,400행 비열등 + 실측 공유 풀 엔진 contest로. 퇴출: J−R32 ≤ −2.5, 또는 J 커널이 roofline의 ≥60%인데도 모델 J/R32 <1.0. 중간: 커널이 roofline의 <60%이면 판정 대신 커널 작업으로 분류(E-0126 계열); 정확도가 −2.5~−0.5이면 3,400행 정확도 단계만 실행하고 처리량 단계는 보류"}
- {id: "K2", verdict: REJECT, class: incremental, pattern: "cannot-fail", parent: "E-0117 (PARK feasibility: joint state-head + K-block demotion score; 잦은 순위 불일치, 매우 작은 teacher-forced regret)", missing: "", searched: "2026-12-15 web: 'hybrid linear attention KV cache quantization conditioned on recurrent state precision future query forecast 2026' (미래 query 예측을 state 코덱에 조건화한 연구 없음); map.jsonl의 arXiv:2611.01909, 2510.00636, 2610.07643 항목 재사용", nearest: "arXiv:2611.01909 Who Asks, Who Answers (state 이식이 retrieval의 97–99%를 바꿈, 실제 코덱 크기의 섭동이나 긴 출력에서는 미측정); arXiv:2510.00636 Expected Attention (코덱 무관 미래 query 분포); arXiv:2610.07643 LORE-KV (샘플링 미래 query, 1.46–2.77× 오버헤드); 내부 E-0117", shown: "linear-attention state가 query를 만든다(Who Asks); 코덱 무관 미래 query 예측으로 KV 선택이 가능하다(EA, LORE); 내부 E-0117: state를 반영한 점수는 KV 순위를 자주 바꾸지만 teacher-forced regret은 매우 작음", open: "같은 비용 KV 강등 두 개 중 선택에서 state 코덱 라벨이 live-query/pooled 예측 대비 전체 답안 MATH를 ≥3점 올리는가", reason: "(1) 헤드룸 관문이 실패할 수 없음: A/B는 강등 후 다른 샘플 경로이므로, 선택이 무의미해도 사후 best-of-{A,B}는 대략 불일치율/2만큼 부풀려짐(E-0121 환산 불일치 0.17이면 효과 0에서도 약 +8.5점). 'UCB <3이면 퇴출'이 발동할 수 없음(D-009의 상한이 null과 구분되지 않음). (2) 가치: 고정 state 일정 아래 한 시점의 두 동일 비용 강등 중 선택기에 코덱 라벨 입력 하나를 더하는 것. 가장 가까운 내부 결과 E-0117이 이 행동군의 국소 regret이 매우 작다고 이미 보였고, 이기더라도 '선택기 특징 추가'라 주요 학회 리뷰어가 incremental로 볼 것. 지면 시 퇴출되는 것도 특징 하나뿐", contribution: "이기면: Qwen3.5-4B 96MB에서 KV 강등 선택을 state 코덱에 조건화하면 코덱 무관 미래 query 예측보다 MATH ≥3점 → 하이브리드 KV 할당기는 state 정밀도를 입력으로 써야 함. 지면: 코덱 라벨은 KV 선택에 정보가 없음(같은 결정 시점 한정)", repair: "(a) 헤드룸 null: 각 item에서 best-of-{A,B}를 best-of-{A, A'}(같은 선택, 강등 후 다른 seed)과 paired 비교하고, 그 차이의 UCB를 헤드룸으로 사용. (b) moderate가 되려면 state 정밀도를 입력이 아닌 공동 행동으로: 같은 바이트에서 'state head 강등 vs KV 그룹 강등'을 고르는 결정(D1)에 query 경로 예측이 코덱 무관 비율 규칙보다 이기는지로 재구성하고, E-0117의 불일치 사례 regret 분포로 ≥3점이 가능한지 먼저 보일 것", accept_if: "", design: ""}
```

```searches
searches:
- {query: "vLLM mamba_ssm_cache_dtype float16 float32 Qwen3.5 gated deltanet state dtype accuracy", where: "web (vLLM docs, forum)", hits: ["vLLM docs gdn_linear_attn (state dtype from mamba_ssm_cache_dtype)", "discuss.vllm.ai Float32 Qwen3.5 4B Load"], open: "vLLM은 GDN state dtype을 mamba_ssm_cache_dtype으로 설정 가능; Qwen3.5에서 fp16 vs fp32 state의 정확도 측정 결과는 없음"}
- {query: "hybrid linear attention KV cache quantization conditioned on recurrent state precision future query forecast 2026", where: "web / arXiv", hits: ["arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization", "arXiv:2608.30386 DASC", "arXiv:2609.30950 Low-Bit Recurrent States", "arXiv:2609.38166 LeapQuant"], open: "state 코덱에 조건화한 미래 query 예측으로 KV를 선택하는 연구 없음"}
refs:
- {id: "vllm-docs-gdn_linear_attn", title: "gdn linear attn", url: "https://docs.vllm.ai/en/v0.20.2/api/vllm/model_executor/layers/mamba/gdn_linear_attn/", checked: "2026-12-15"}
```

Sources:
- [vLLM docs: gdn_linear_attn](https://docs.vllm.ai/en/v0.20.2/api/vllm/model_executor/layers/mamba/gdn_linear_attn/)
- [vLLM forum: Float32 Qwen3.5 4B Load](https://discuss.vllm.ai/t/float32-qwen3-5-4b-load/2858)
- [Joint KV-Cache and Recurrent-State Quantization (arXiv:2611.38968)](https://arxiv.org/pdf/2611.38968)
- [DASC (arXiv:2608.30386)](https://arxiv.org/pdf/2608.30386)
- [Low-Bit Recurrent States in Hybrid Language Models (arXiv:2609.30950)](https://arxiv.org/pdf/2609.30950)
- [LeapQuant (arXiv:2609.38166)](https://arxiv.org/pdf/2609.38166)
