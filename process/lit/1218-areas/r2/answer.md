2026-12-18 기준으로 문헌 지도에 추가할 논문 12편을 확인했다. 기존 지도에 있는 PACE와 LeapQuant는 신규 항목에서 제외했다.

- **PW의 지연과 주기적 라운딩은 서로 다른 연산이다.** GGA+PW는 최근 쓰기가 저비트 과거 상태에 합쳐지는 시점을 늦추면서, 과거 상태 자체는 매 스텝 재양자화한다. ReplaySSM은 체크포인트 갱신을 16토큰마다 수행하고 읽기와 갱신의 정밀도를 분리했다. Qwen3.5-4B의 GPQA-Diamond에서 공유 NVFP4 체크포인트는 FP32 대비 −3.2%p, NVFP4 읽기와 FP8 갱신 조합은 +1.5%p였다. 두 체크포인트와 버퍼를 쓰는 방식이므로 동일 상태 비트에서의 비교로 해석할 수 없다. [GGA+PW §4.3](https://arxiv.org/html/2610.39931#S4.SS3), [ReplaySSM 부록 E.4](https://arxiv.org/html/2610.13778)
- **공동 KV·상태 배분을 직접 다룬 선행 결과가 있다.** Qwen3.5-4B에서 KV4+S6에 오차 피드백을 적용하면 GSM8K 정확도는 55.5%, BF16 기준은 60.0%였다. 표 1의 32%는 명목 캐시 크기다. §4.3의 요청별 16비트 상태 잔차를 더하면, 512토큰에서 같은 명목 계산 기준으로 약 92~93%가 된다. 4K·32K Pareto 도표는 512토큰에서 측정한 손실을 고정하고 저장량을 외삽했다. [공동 양자화 논문 표 1, §3.3, §4.3–4.4](https://arxiv.org/html/2611.38968)
- **짧은 대리 지표와 긴 생성 정확도의 차이가 관찰됐다.** HybridGDN-FLA는 64토큰 경계에서 고정 입력의 다음 토큰 일치율을, 4토큰 경계에서 256스텝 자유 생성의 위치 일치율을 측정했다. ReplaySSM의 공유 NVFP4는 RULER-128K에서 모든 모델이 FP32 대비 0.3%p 이내였지만, 긴 GPQA-Diamond 생성에서는 모델에 따라 3.2~31.3%p 하락했다. 검토한 논문에서 W4 고정 Qwen3.5-4B의 **측정된 피크 런타임 메모리**를 맞춘 공동 배분 순위를 16K 상한의 긴 생성 정확도와 긴 입력 정확도로 함께 검증한 결과는 확인하지 못했다. [HybridGDN-FLA 표 6–7](https://arxiv.org/html/2612.01267), [ReplaySSM 표 12–13](https://arxiv.org/html/2610.13778)

```searches
searches:
- {query: "arxiv recurrent state GDN quantization Dec 2026 after:2026-12-01 before:2026-12-19", where: "웹 검색 / arXiv", hits: ["arXiv:2612.07603 Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", "arXiv:2612.02307 Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", "arXiv:2612.01267 How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?"], open: "활성 상태와 재사용 체크포인트의 비용 차이, 4K 단답 평가, 256스텝 생성에서의 토큰 일치율"}
- {query: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs arxiv", where: "웹 검색 / arXiv", hits: ["arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"], open: "오차 피드백 잔차를 포함한 실제 피크 메모리와 길이별 생성 정확도"}
- {query: "SPARE low rank recurrent state compression Mamba arxiv", where: "웹 검색 / arXiv", hits: ["arXiv:2611.14246 SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving", "arXiv:2611.07552 SPARE: State-Aware Recurrent Memory Compression for Efficient Hybrid Language Models"], open: "약한 검색 신호의 손실과 랭크 선택, 동일 비트 저정밀 상태 방식과의 비교"}
- {query: "recurrent state quantization Gated DeltaNet pure write GGA+PW arxiv Qwen3.5", where: "웹 검색 / arXiv", hits: ["arXiv:2610.39931 Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", "arXiv:2610.15709 Preserving Updates in Low-Bit Recurrent State Quantization"], open: "과거 상태의 라운딩 주기와 최근 쓰기의 병합 지연, 작은 갱신의 소실 및 역전"}
- {query: "site:arxiv.org recurrent state quantization ReplaySSM STEPQuant DAMP Q-Mamba decay weighted allocation LRB BDR", where: "웹 검색 / arXiv / GitHub 코드 공개 확인", hits: ["arXiv:2610.13778 ReplaySSM: Cache SSM Inputs, Not State", "arXiv:2609.38169 STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization", "arXiv:2608.27513 DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization"], open: "읽기와 갱신의 체크포인트 비용, 장기 기억 채널의 정밀도, 낮은 비트에서의 장문 추론 손실"}
- {query: "linear attention recurrent state quantization LRB BDR decay weighted allocation Qwen arxiv", where: "웹 검색 / arXiv", hits: ["arXiv:2611.01864 Quantizing Recurrent Language Models Is Easier Than You Think"], open: "확률적 라운딩의 포맷 의존성과 과제별 유효 비트 하한"}
refs:
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", url: "https://arxiv.org/html/2612.07603", checked: "2026-12-18"}
- {id: "arXiv:2612.02307", title: "Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", url: "https://arxiv.org/html/2612.02307", checked: "2026-12-18"}
- {id: "arXiv:2612.01267", title: "How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?", url: "https://arxiv.org/html/2612.01267", checked: "2026-12-18"}
- {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968", checked: "2026-12-18"}
- {id: "arXiv:2611.14246", title: "SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving", url: "https://arxiv.org/html/2611.14246", checked: "2026-12-18"}
- {id: "arXiv:2611.07552", title: "SPARE: State-Aware Recurrent Memory Compression for Efficient Hybrid Language Models", url: "https://arxiv.org/html/2611.07552", checked: "2026-12-18"}
- {id: "arXiv:2611.01864", title: "Quantizing Recurrent Language Models Is Easier Than You Think", url: "https://arxiv.org/html/2611.01864", checked: "2026-12-18"}
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931", checked: "2026-12-18"}
- {id: "arXiv:2610.15709", title: "Preserving Updates in Low-Bit Recurrent State Quantization", url: "https://arxiv.org/html/2610.15709", checked: "2026-12-18"}
- {id: "arXiv:2610.13778", title: "ReplaySSM: Cache SSM Inputs, Not State", url: "https://arxiv.org/html/2610.13778", checked: "2026-12-18"}
- {id: "arXiv:2609.38169", title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization", url: "https://arxiv.org/html/2609.38169", checked: "2026-12-18"}
- {id: "arXiv:2608.27513", title: "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization", url: "https://arxiv.org/html/2608.27513", checked: "2026-12-18"}
papers:
- id: "arXiv:2612.07603"
  title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving"
  date: "2026-12"
  result: "표 1의 Qwen3.5-9B 제로샷 MATH-500은 FP32 67.5%, StateTier −0.6±0.9%p, 활성 BF16 상태 −11.1±1.2%p였다. 재사용 부하에서는 StateTier가 +0.2±0.8%p였다. §5.3의 9B 온라인 도구 에이전트 부하에서 SGLang no-buffer 대비 1.2–1.3배 처리량."
  assumption: "§3–4. 활성 요청당 FP32 상태 한 개, 재사용 체크포인트는 값 축 INT8. 두 상태와 KV가 하나의 메모리 풀을 공유한다."
  endpoint: "§5.1–5.3. 문제당 두 샘플, 생성 상한 16K, MATH-500 짝 비교 정확도 및 서빙 처리량."
  open: "§5.5. 같은 동시성에서 활성 FP32 상태는 16비트 상태보다 토큰당 상태 전송량이 두 배다. 단일 GPU의 GPU 상주 프리픽스 캐싱에서 검증했다."
  contradicts: "STEPQuant와 DAMP의 활성 상태 압축이 겨냥하는 비용과 별개로, FP32 활성 상태를 유지한 채 예약 슬롯 및 체크포인트 비용을 줄여 처리량을 높였다. 동일 활성 상태 비트 비교는 미확인."
- id: "arXiv:2612.02307"
  title: "Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual"
  date: "2026-12"
  result: "표 1A의 Qwen3.5-4B, 배치 1에서 Plane INT8은 원래 상태 원소당 환산 약 4.44비트에 RULER 95.92%, LongBench 38.318점이었다. FP32는 95.96%, 38.438점이었다."
  assumption: "가중치를 고정하고 층·요청 간 공유 값 기저를 보정한다. 새 쓰기는 최대 한 방향을 추가하며, 읽기 이후 적응 잔차를 평면 회전 또는 스펙트럼 절단으로 줄인다."
  endpoint: "표 1 및 §5.1. 4K 프롬프트의 정확도와 지속 상태 저장량. 상태 비트 환산은 기저와 스케일을 포함한 표의 FP32 대비 압축률 기준."
  open: "§5.1. 평가 출력은 대체로 짧다. 소배치 eager 요청 지연은 4.5–6.8% 증가했다. 전체 RULER에 랭크 선별에 쓰인 프롬프트 3.2%가 포함되며 2B 제외 재채점도 보고했다."
  contradicts: "저자 구현 PACE-4는 약 5.03비트/원소에서 RULER 96.06%, LongBench 39.008점으로 소폭 앞섰다. Plane은 저장량이 더 작았으며 동일 비트 순위는 미확인."
- id: "arXiv:2612.01267"
  title: "How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?"
  date: "2026-12"
  result: "표 6의 4B에서 Bilateral Ruiz는 약 8.27비트/원소로 고정 입력 macro top-1 일치율 98.78%, 동일 저장량의 행별 INT8은 95.32%였다. 표 7의 Po2 Dual-Slab은 약 6.27비트/원소에서 AIME 위치 일치율 54.59%, STEPQuant 6-bit+pivots는 약 6.40비트/원소에서 49.07%였다."
  assumption: "§5.1 및 부록 C.2. 행·열 스케일로 상태의 전체 랭크를 보존한다. 비교표의 상태 저장량을 Dense FP32 기준 비트/원소로 환산했다."
  endpoint: "표 6은 W=64 고정 입력 토큰 일치율, 표 7은 W=4에서 256스텝 자유 생성의 FP32 토큰 위치 일치율."
  open: "256스텝 결과에 최종 문제 정답률과 장문 생성의 공동 KV·상태 피크 메모리 비교는 확인되지 않았다."
  contradicts: "표 6의 동일 평가에서 SinkState SVD와 SEED보다 상태의 약한 성분을 잘 보존했고, 표 7에서 저자 구현 STEPQuant보다 토큰 일치율이 높았다. 원 논문의 전체 서빙 성능에 대한 반증은 아니다."
- id: "arXiv:2611.38968"
  title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"
  date: "2026-11"
  result: "표 1의 Qwen3.5-4B KV4+S6+EF는 GSM8K 55.5%, BF16 60.0%, 4K/16K 평균 NIAH는 양쪽 모두 100%, WikiText-2 ΔNLL은 +0.044 nat/token. 512토큰의 명목 캐시 32%에 §4.3의 요청별 잔차 16비트를 더하면 동일 명목 기준 약 92–93%."
  assumption: "§4–5. BF16 모델과 그룹 128 비대칭 fake quantization. 프리필 끝에서 한 번, 디코드 중 매 토큰 상태를 양자화한다. EF는 전체 상태 크기의 BF16 잔차를 유지한다."
  endpoint: "표 1 및 §4.4. 기본 손실 평가는 총 512토큰 중 디코드 256토큰, GSM8K thinking은 200문제 단일 시드, NIAH는 4K/16K."
  open: "§4.4 및 §8 제한점. 4K/32K Pareto의 손실은 512토큰에서 고정했다. 실제 저비트 커널, 피크 메모리, 4B의 장문 생성에서의 비트 교환 순위는 미확인."
  contradicts: "§7.4의 저자 설정에서는 저비트 stochastic rounding이 결정론적 라운딩보다 나빴다. LoReS와 DAMP는 다른 포맷·그룹 축·비트에서 stochastic rounding의 이득을 보고했다."
- id: "arXiv:2611.14246"
  title: "SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving"
  date: "2026-11"
  result: "§5.2 그림 8에서 디코드 기하평균 1.25배, 최대 1.58배. 피크 상태 메모리는 FP32 기준 0.38–0.63배로 원래 상태 원소당 약 12.2–20.2비트에 해당한다. 24개 모델-과제 쌍의 정확도 변화는 −1.6~+2.6%p."
  assumption: "§4–5. FP32 상태를 적응 저랭크 인자로 유지하고 CPU에서 비동기 SVD 정리. RTX PRO 6000 한 장과 PCIe 5.0 호스트에서 네 GDN/Mamba-2 모델을 평가했다."
  endpoint: "피크 GPU 상태 메모리, 종단 디코드 속도, 여섯 벤치마크 점수."
  open: "§5.2–5.3. 소배치 이득이 작고 Qwen-80B의 피크 메모리 절감이 가장 작았다. 비교 저비트 코덱을 동일 비용으로 맞춘 결과는 미확인."
  contradicts: "LeapQuant는 주기적 양자화, SinkState는 저랭크 상태 유지로 상태 트래픽을 줄인다. HybridGDN-FLA 표 6의 자체 비교에서는 SVD가 보존하지 못한 약한 성분에서 토큰 일치율이 떨어졌다."
- id: "arXiv:2611.07552"
  title: "SPARE: State-Aware Recurrent Memory Compression for Efficient Hybrid Language Models"
  date: "2026-11"
  result: "표 1의 OLMo Hybrid 7B에서 원래 상태 원소당 8비트 상당의 동일 용량으로 SPARE-H 61.55%, SPARE-U 60.02%, DRRQR 45.71%. Dense FP32는 60.10%. 피크 디코드는 각각 Dense의 1.431배, 1.532배, 1.561배."
  assumption: "v3 §3–4.1. BF16 가중치와 FP32 상태 인자, 오프라인 상태 PCA 및 이질적 랭크 배분. OLMo GDN과 Granite Mamba-2에 적용했다."
  endpoint: "여섯 검색 과제의 평균 Contains Accuracy와 요청당 상태 저장량. 그림 2 처리량은 128토큰 프리픽스와 64스텝 생성."
  open: "§4.2. 과제별 민감도가 다르고 이질적 랭크는 균일 랭크보다 피크 처리량이 낮았다. 8–16K 추론 출력은 미확인."
  contradicts: "DRRQR 대비 같은 상태 용량에서 평균 검색 정확도가 높았고 피크 처리량은 낮았다."
- id: "arXiv:2611.01864"
  title: "Quantizing Recurrent Language Models Is Easier Than You Think"
  date: "2026-11"
  result: "부록 G 표 21의 Qwen3.5-9B에서 유효 5비트 상태는 GSM8K 93.1%, AIME pass@1 25.0%였고 FP32는 각각 95.9%, 83.3%였다. 유효 8비트에서는 96.4%, 80.0%였다."
  assumption: "§4–5. LoReS는 회전하지 않은 값 축 그룹, 대칭 absmax 스케일, stochastic rounding을 사용하고 감쇠 강도에 따라 헤드 정밀도를 배분한다."
  endpoint: "표 21의 과제 정확도와 유효 비트. 표 22의 Qwen3.5 기준 생성 중앙값은 GSM8K 2,096토큰, AIME 25,223토큰."
  open: "§4.2 및 부록 G. 유효 5비트의 GSM8K 결과가 장문 AIME에 이어지지 않았다. INT8에서도 Kimi-Linear의 라운딩 손실은 예산 소진만으로 설명되지 않았다."
  contradicts: "arXiv:2611.38968의 저비트 실험과 달리 이 논문의 값 축 INT8에서는 stochastic rounding이 장문 생성에 유리했다. §4.2에서 Hadamard 회전이 한 스텝 오차를 줄이면서 반복 재양자화의 스케일 팽창을 키울 수 있음을 보였다."
- id: "arXiv:2610.39931"
  title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows"
  date: "2026-10"
  result: "표 1의 Qwen3.5-4B에서 GGA@4+PW-S8은 MATH 97.30%, AIME 74.00%, 7과제 평균 69.83%. 같은 PW-S8을 쓴 STEP@4는 각각 94.00%, 54.67%, 63.67%. 부록 B.5에서 GGA@4+PW-S8은 큐 포함 약 5.78비트/원소."
  assumption: "§4.2–4.3. WikiText-2 학습 자료로 헤드별 미래 손실 민감도를 보정한다. 과거 상태는 매 스텝 재양자화하며 최근 쓰기 인자 8개를 FP8 큐에서 전파하다 병합한다."
  endpoint: "표 1의 과제별 정확도와 부록 B.5의 지속 상태 비트/원소. §4.3.2 식 15–19 및 알고리즘 1에 병합 시점 명시."
  open: "§6. 일부 출력은 토큰 상한에 닿거나 반복으로 종료됐다. 전용 PW 추론 커널, 창 길이·큐 정밀도의 체계적 비교, PACE와의 동일 비용 실측은 미확인."
  contradicts: "같은 PW에서 STEPQuant 배분보다 Qwen3.5-4B의 다수 과제에서 높았으나 HumanEval+는 81.10% 대 82.62%였다."
- id: "arXiv:2610.15709"
  title: "Preserving Updates in Low-Bit Recurrent State Quantization"
  date: "2026-10"
  result: "표 2의 1.3B GDN, PG-19 8K에서 5.25비트/원소 LRB+BDR의 PPL은 72.28. FP32 66.84, 4.50비트 INT4 220.36, 같은 4.50비트 INT4+Had 137.94."
  assumption: "§3. 저랭크 우회 버퍼가 작은 갱신을 모아 충분히 커진 성분을 병합한다. BDR은 임계값을 넘는 역방향 라운딩을 갱신 방향으로 보정한다."
  endpoint: "§4 표 2. PG-19와 WikiText-103의 단어 단위 PPL, 1K–8K 문맥, 디코드 평균 저장 비트/원소."
  open: "§6 제한점. 네 1.3B 순환 모델을 평가했고 GDN과 Mamba2는 자체 사전학습 체크포인트였다. GQA 혼합 모델과 W4 조합은 미검증."
  contradicts: "§3.2와 부록 A.5에서 BDR은 단일 스텝 반올림 오차를 키우면서 모델 지표를 개선했다. INT4+Had와의 대표 비교에는 0.75비트/원소의 비용 차이가 있다."
- id: "arXiv:2610.13778"
  title: "ReplaySSM: Cache SSM Inputs, Not State"
  date: "2026-10"
  result: "그림 2의 배치 256, L=16, FP32 상태에서 표준 디코드는 튜닝한 vLLM 대비 1.20–1.47배. 표 12의 Qwen3.5-4B GPQA-Diamond는 FP32 76.3%, 공유 NVFP4+SR −3.2%p, NVFP4 읽기/FP8+SR 갱신 +1.5%p."
  assumption: "§3 및 §7.4. 최근 SSM 입력을 저장하고 16토큰마다 체크포인트를 갱신한다. 분리 방식은 저정밀 읽기 복사본의 오차가 다음 갱신에 들어가는 경로를 제거한다."
  endpoint: "§5–7 및 부록 E.4. 처리량, 길이별 짝 비교 정답률, 128K RULER. 생성 상한에 닿은 답은 오답 처리."
  open: "읽기 복사본, 갱신 체크포인트, 입력 링의 비용이 함께 든다. 표 12의 정확도 비교를 동일 상태 비트 비교로 검증하지 않았다. Nemotron Nano는 체크포인트 분리 후에도 GPQA에서 5.6–6.7%p 하락."
  contradicts: "단일 체크포인트의 정밀도만으로 읽기와 갱신을 처리하는 비교군보다 장문 정확도가 높았다. LeapQuant와 GGA+PW에 대한 동일 비용 직접 대결은 미확인."
- id: "arXiv:2609.38169"
  title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization"
  date: "2026-09"
  result: "표 1의 BF16 가중치 Qwen3.8-27B에서 STEPQuant 6.36비트/원소는 AIME 2026 87.24%, MATH-500 97.35%. DAMP 6.38비트는 19.79%, 77.90%. FP32는 87.71%, 97.60%."
  assumption: "상태 오차의 기억 수명과 읽기 민감도로 정밀도를 배분하고 키 행·값 열 스케일을 함께 맞춘다."
  endpoint: "§실험 및 표 1. BF16 가중치 장문 추론 정확도와 유효 상태 비트. 별도로 32K/128K RULER NIAH를 평가했다."
  open: "부록 I. 어려운 장문 추론, 특히 일부 희소 MoE에서 4비트 성능 격차가 남았다. 고정 W4 4B에서의 동일 피크 메모리 공동 배분은 미확인."
  contradicts: "저자 표 1의 비슷한 상태 저장량에서 DAMP를 앞섰다. GGA+PW 표 1에서는 Qwen3.5-4B/9B의 별도 STEPQuant 구현을 GGA가 앞서므로 체크포인트와 비교 구현에 의존한다."
- id: "arXiv:2608.27513"
  title: "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization"
  date: "2026-08"
  result: "표 1의 Qwen3.6-35B-A3B에서 DAMP INT8은 스케일·제로포인트 포함 9.9비트/원소로 AIME 2026 83.82%, LiveCodeBench-v6 85.67%. FP32는 85.46%, 86.95%, 균일 INT8 9.0비트는 18.48%, 32.23%."
  assumption: "식 15. 보정 상태의 국소 양자화 오차에 이후 감쇠의 제곱 곱을 반영한다. 헤드마다 동일 개수의 민감한 키 채널을 고정밀로 유지한다."
  endpoint: "§6 및 표 1. GDN/KDA 모델의 과제 정확도와 메타데이터를 포함한 상태 비트/원소."
  open: "부록 F. INT4·NVFP4를 저정밀 포맷으로 사용한 변형은 FP32 정확도를 회복하지 못했다. W4 Qwen3.5-4B에서 동일 비용으로의 이전은 미확인."
  contradicts: "같은 논문의 9.0비트 INT8+SR 대비 보존 성능이 높았고 비용은 0.9비트/원소 증가했다. 이후 STEPQuant의 약 6.4비트 비교에서 DAMP 저비트 구현이 크게 뒤처졌다."
```