12월 15일까지 확인한 공개 자료에서 가장 가까운 공동 압축 결과는 Qwen3.5-4B의 **KV 4비트 + 순환 상태 6비트 + 오차 피드백**이다. 총 길이 512토큰에서 논문 산정 캐시 용량은 41.9 MB에서 13.6 MB로 줄었고, GSM8K 200문항 정답률은 60.0%에서 55.5%였다. 이 결과는 고정 정밀도의 모의 양자화에서 나왔다. **여러 요청별 바이트 상한에서 출력이 길어짐에 따라 활성 KV와 상태를 함께 재배분하고, 같은 실측 메모리에서 장문 생성의 정답률·종료율을 비교한 결과는 확인하지 못했다.** [공동 양자화 논문, 표 1 및 §§6.6–6.7](https://arxiv.org/html/2611.38968)

아래 12편은 `literature.md`의 논문 항목에 없던 ID다. 기존 검색 메모가 언급한 공동 양자화·LoReS·RateQuant 등은 원문 수치와 적용 범위를 확인한 비교 근거로 포함했다. 논문의 표와 방법을 대조했으며 공개 코드는 실행하지 않았다.

```searches
searches:
- {query: 'site:arxiv.org "recurrent state" quantization after:2026-12-12 before:2026-12-16 / site:arxiv.org "KV cache" quantization after:2026-12-13 before:2026-12-16', where: "arXiv 웹 색인", hits: [], open: "이 날짜 범위의 검색 결과에서 활성 KV와 상태의 공동 재배분을 검증한 추가 원문을 확인하지 못함"}
- {query: "Ark Attention Routing Kernels arxiv hybrid recurrent", where: "arXiv / 저자 프로젝트 페이지", hits: ["arXiv:2612.06276 Not Every Token Deserves Softmax"], open: "학습한 라우팅과 고정 체크포인트의 추론 중 비트 변경 사이의 비교"}
- {query: "joint KV cache recurrent state quantization hybrid Qwen3.5 HybridQuant arxiv", where: "arXiv / 본문 인용", hits: ["arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", "arXiv:2609.04434 What Attention Recalls and Recurrence Controls in Hybrid Language Models"], open: "고정 정밀도 공동 압축과 채널 제거 실험에서 요청별 동적 배분으로 이어지는 근거"}
- {query: "recurrent state quantization scale feedback Jiang LoReS Gradient GGA arxiv / recurrent state quantization observability Gramian GGA LeapQuant DAMP STEPQuant", where: "arXiv / HybridQuant 및 LoReS 참고문헌", hits: ["arXiv:2611.01864 LoReS", "arXiv:2610.39931 GGA+PW", "arXiv:2610.15139 When Dynamic Scaling Fails", "arXiv:2609.38169 STEPQuant", "arXiv:2609.38166 LeapQuant", "arXiv:2609.30950 Low-Bit Recurrent States", "arXiv:2609.04490 When Quantization Breaks Memory", "arXiv:2608.27513 DAMP"], open: "상태 쓰기 주기, 스케일 피드백, 정밀도별 반올림 효과를 동일 모델·바이트·생성 조건에서 비교한 결과"}
- {query: "KV cache quantization error bound rate distortion bit allocation arxiv 2026 / KV cache quantization Hessian Fisher error attention output mixed precision 2026", where: "arXiv / OpenReview 웹 색인", hits: ["arXiv:2610.17970 AlignPred", "arXiv:2608.14191 KV Cache Compression Through the Lens of Transform Coding", "arXiv:2605.06675 RateQuant"], open: "복원 오차, 어텐션 출력 오차, 정답률이 서로 다른 비용 조건에서 측정됨"}

refs:
- {id: "arXiv:2612.06276", title: "Not Every Token Deserves Softmax", url: "https://arxiv.org/html/2612.06276", checked: "2026-12-15"}
- {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968", checked: "2026-12-15"}
- {id: "arXiv:2611.01864", title: "Quantizing Recurrent Language Models Is Easier Than You Think", url: "https://arxiv.org/html/2611.01864", checked: "2026-12-15"}
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931", checked: "2026-12-15"}
- {id: "arXiv:2610.17970", title: "AlignPred: Error-Controlled KV Cache Compression via Alignment and Predictive Coding", url: "https://arxiv.org/html/2610.17970", checked: "2026-12-15"}
- {id: "arXiv:2610.15139", title: "When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", url: "https://arxiv.org/html/2610.15139", checked: "2026-12-15"}
- {id: "arXiv:2609.38169", title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization", url: "https://arxiv.org/html/2609.38169", checked: "2026-12-15"}
- {id: "arXiv:2609.38166", title: "LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization", url: "https://arxiv.org/html/2609.38166", checked: "2026-12-15"}
- {id: "arXiv:2609.30950", title: "Low-Bit Recurrent States in Hybrid Language Models", url: "https://arxiv.org/html/2609.30950", checked: "2026-12-15"}
- {id: "arXiv:2609.04490", title: "When Quantization Breaks Memory: Recurrent-State Write-Back in Low-Precision Temporal Inference", url: "https://arxiv.org/html/2609.04490", checked: "2026-12-15"}
- {id: "arXiv:2609.04434", title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models", url: "https://arxiv.org/html/2609.04434", checked: "2026-12-15"}
- {id: "arXiv:2608.27513", title: "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization", url: "https://arxiv.org/html/2608.27513", checked: "2026-12-15"}
- {id: "arXiv:2608.14191", title: "KV Cache Compression Through the Lens of Transform Coding", url: "https://arxiv.org/html/2608.14191", checked: "2026-12-15"}
- {id: "arXiv:2605.06675", title: "RateQuant: Optimal Mixed-Precision KV Cache Quantization via Rate-Distortion Theory", url: "https://arxiv.org/html/2605.06675", checked: "2026-12-15"}

papers:
- id: "arXiv:2612.06276"
  title: "Not Every Token Deserves Softmax"
  date: "2026-12"
  result: "약 2B 모델의 표 3에서 Ark는 상태와 KV를 합쳐 2,530만 원소를 저장한다. GDN 1:6은 3,750만 원소를 쓰며, 8K NIAH-MK3 점수는 Ark 27.8, GDN 1:6 33.8이다. 표 6의 800M 동일 원소 수 비교에서 FDA 점수는 Ark 81.3, 가장 좋은 추론 시 축출 정책 41.9다."
  assumption: "층·KV 그룹마다 학습한 라우터가 토큰을 KV 또는 순환 상태로 보낸다. 순환 분기는 스칼라 감쇠를 사용한다."
  endpoint: "검색·추출 점수, 캐시와 상태의 원소 수."
  open: "한계 절에서 모든 입력에 하나의 보존율 목표를 쓰며 KV가 길이에 따라 계속 증가한다고 밝힌다. 비트 정밀도를 바꾸는 고정 체크포인트 평가와 실측 바이트 상한은 확인되지 않았다."
  contradicts: "표 6에서 같은 원소 수의 가장 좋은 축출 기준선을 앞선다. 표 3의 어려운 8K 다중 키 과제에서는 GDN 1:6이 앞선다."

- id: "arXiv:2611.38968"
  title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"
  date: "2026-11"
  result: "표 1과 §§6.6–6.7에서 Qwen3.5-4B KV4/S6+오차 피드백은 512토큰 기준 13.6 MB 대 bf16 41.9 MB, 초과 NLL +0.044 nat/token, GSM8K 55.5% 대 60.0%(짝지은 McNemar p=0.31), NIAH 100%다. 같은 공동 설정에서 피드백을 빼면 GSM8K 10.0%다. KV4/S8+피드백은 40% 용량에서 NLL −0.001 nat/token과 NIAH 100%를 기록했다."
  assumption: "알고리즘 1은 K와 V 모두 토큰별 g128을 쓰고, 상태를 디코드 매 토큰 저장할 때 재양자화한다. 오차 피드백은 잔차를 다음 쓰기로 넘긴다."
  endpoint: "512토큰 캐시 산정 MB, WikiText-2 교사 강제 NLL, GSM8K 200문항, 4K·16K NIAH."
  open: "한계 절의 모의 양자화다. 언어 모델링은 주로 256 디코드 토큰이며 1,024토큰을 추가 확인했다. KV4/S8+피드백의 GSM8K는 표 1에서 미평가다. 여러 상한 아래 생성 중 재배분과 패킹 실측은 확인되지 않았다."
  contradicts: "같은 연구의 6비트 상태+피드백이 8비트 상태+최근접 반올림보다 GSM8K에서 높다(56.0% 대 34.5%). 정밀도 순서가 반올림 방식에 따라 바뀐다."

- id: "arXiv:2611.01864"
  title: "Quantizing Recurrent Language Models Is Easier Than You Think"
  date: "2026-11"
  result: "부록 G 표 20에서 Qwen-3.5의 상태 INT8 AIME avg@32는 확률적 반올림 79.5%, 최근접 반올림 54.0%, FP32 82.3%다. 표 19의 GSM8K에서 값 축 그룹화와 확률적 반올림을 함께 쓰면 INT6 95.3%, INT4 8.0%, FP32 95.9%다."
  assumption: "LoReS는 값 축 그룹화, 대칭 absmax 스케일, 느리게 감쇠하는 상태의 정밀도 우대, 확률적 반올림을 결합한다. §4의 국소 근사는 반복 오차를 직접 포함하지 않는다."
  endpoint: "자유 생성 정확도(%), 부록 G의 응답 길이와 생성 상한 도달률."
  open: "표 23에서 Kimi-Linear의 일부 최근접 반올림 조건은 응답이 짧아지면서 정확도가 하락한다. KV와 상태의 공동 메모리 상한은 확인되지 않았다."
  contradicts: "arXiv:2610.15139의 INT4 NLL 악화 및 INT8 NLL 비교와 효과 방향이 다르다. 스케일·그룹화·평가 지표가 달라 동일 조건의 반증은 확인되지 않았다."

- id: "arXiv:2610.39931"
  title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows"
  date: "2026-10"
  result: "Qwen3.5-4B에서 GGA@4+PW-S8은 상태 5.784 bit/value로 AIME 74.00%, HMMT 57.58%를 기록했다. STEP@4+PW-S8은 5.790 bit/value로 각각 54.67%, 37.58%다. 표 8에서 100K 생성 상한 도달률은 STEP@4 36.66%, GGA@4+PW-S8 4.61%, FP32 4.54%다."
  assumption: "§4는 기준 궤적의 미래 손실 기울기 제곱으로 상태 양자화 잔차의 좌표별 비용을 매긴다. 최근 8개 쓰기는 FP8 벡터 쌍으로 유지하고 오래된 상태는 매 토큰 재양자화한다."
  endpoint: "과제별 정확도(%), 100K 상한 도달률(%), 큐와 스케일을 포함한 상태 bit/value."
  open: "§6은 반복·상한 도달의 원인 및 창 길이·큐 정밀도별 결과가 일부만 확인됐다고 밝힌다. 비교 비용은 상태 저장량이다."
  contradicts: "arXiv:2609.38169의 배분을 같은 PW 창과 거의 같은 상태 저장량에서 직접 비교해 두 수학 과제에서 앞선다. 표의 다른 과제에서는 우위가 일률적이지 않다."

- id: "arXiv:2610.17970"
  title: "AlignPred: Error-Controlled KV Cache Compression via Alignment and Predictive Coding"
  date: "2026-10"
  result: "§5.2와 표 1에서 FP8에 가까운 복원 오차로 세 모델의 저장량을 FP8 대비 36.9–45.7% 줄였다. 평가한 Rotation+SZ3 구현은 같은 오차 부근에서 1.07–1.10배 저장량과 1.6–2.1배 CPU 디코딩 시간을 썼다."
  assumption: "헤드·층을 정렬한 뒤 블록 내외 예측 잔차를 오차 제한 격자에 양자화한다. 다섯 문서로 맞춘 보조 파라미터는 평가 중 고정한다."
  endpoint: "메타데이터 포함 저장 bit/value, 복원 오차, CPU 코덱 시간. §5.3의 LongBench-Pro는 128K 입력과 최대 1,024 생성 토큰."
  open: "§5.3에서 복원 오차와 과제 점수의 관계가 일부 구간에서 단조롭지 않다. 실시간 GPU의 활성 KV와 상태를 함께 압축하는 비용은 확인되지 않았다."
  contradicts: "표 1에서 같은 복원 오차 부근의 평가용 KVCodec·KVTC-style·Rotation+SZ3 구현보다 저장량이 낮다. GPU 상주 KIVI·TurboQuant는 별도 참조점이다."

- id: "arXiv:2610.15139"
  title: "When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs"
  date: "2026-10"
  result: "표 1의 GDN-0.8B 16문서, 양자화 노출 2,048토큰에서 초과 NLL은 동적 INT4 +5.47, 스케일 상한 +3.58, 상한+이상치 정확 저장 +3.40, 그룹별 INT4 +2.09 nat/token이다. §8에서 확률적 반올림은 기준 스케일을 고정한 INT4에 +6.71 nat/token을 더했다."
  assumption: "같은 목표 연속 문장을 채점하면서 저정밀도에 노출된 선행 스텝 수를 바꾼다. 정밀 기준 상태의 스케일을 공급하는 개입으로 스케일과 상태의 되먹임을 분리한다."
  endpoint: "짝지은 초과 NLL(nat/token), 상태 노름, 양자화 노출 토큰 수."
  open: "스케일 폭주를 억제해도 기능 손실이 크게 남는다. 남은 손실에서 순간 오차와 반복 누적이 차지하는 비중은 분리되지 않았다."
  contradicts: "이상치 정확 저장을 스케일 상한에 더했을 때 추가 이득이 뚜렷하지 않았다. arXiv:2611.01864의 INT8 자유 생성 이득과는 정밀도·평가 조건이 다르다."

- id: "arXiv:2609.38169"
  title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization"
  date: "2026-09"
  result: "표 1의 BF16 가중치 Qwen3.8-27B에서 STEPQuant 4.62 bit/value는 AIME 2026 86.25%, MATH-500 97.00%다. FP32 상태는 87.71%, 97.60%, DAMP 6.38 bit/value는 19.79%, 77.90%다. §5.4의 Kimi 균일 4비트는 AIME 평균 63.40K 토큰을 생성하고 정확도는 0%에 가깝다."
  assumption: "누적 상태 오차의 감쇠와 읽기 민감도로 키 행·값 열의 스케일 및 정밀도를 정한다."
  endpoint: "과제별 장문 생성 정확도(%), 상태 bit/value, 생성 토큰 수. Kimi 생성 상한 65,536토큰."
  open: "모델과 평가 설정에 따라 순위가 바뀐다. Qwen3.5-4B의 직접 비교에서는 GGA+PW 결과도 확인해야 하며, 어느 표도 KV와 상태의 동적 공동 상한을 검증하지 않는다."
  contradicts: "arXiv:2608.27513의 DAMP를 표 1의 저비트 조건에서 직접 앞선다. arXiv:2610.39931에서는 동일 창을 적용한 STEP 배분이 GGA에 일부 과제에서 뒤진다."

- id: "arXiv:2609.38166"
  title: "LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization"
  date: "2026-09"
  result: "표 1의 Qwen3.5-9B AIME에서 4비트 LeapQuant 85.0%, 상태용으로 바꾼 4비트 TurboQuant 3.5%, FP32 87.9%다. 6비트 LeapQuant는 87.9%다."
  assumption: "§§3.2–3.3과 §4.1에서 16토큰 창 내부 쓰기를 버퍼링하고 경계에서만 전체 상태를 재양자화한다. 4·6비트 설정은 FP16 보정 벡터 쌍 6개와 FP32 스케일을 사용한다."
  endpoint: "3개 시드 평균 과제별 정확도(%), 상태 잔차의 명목 비트 폭."
  open: "표 1의 명목 비트 폭 비교에 보정 벡터·버퍼·스케일이 있다. 해당 점수의 요청별 전체 KV+상태 바이트 동등성은 확인되지 않았다."
  contradicts: "표 1에서 매 디코드 스텝마다 상태를 재양자화하는 저비트 기준선들을 앞선다. 보정 저장량과 쓰기 주기도 함께 달라진다."

- id: "arXiv:2609.30950"
  title: "Low-Bit Recurrent States in Hybrid Language Models"
  date: "2026-09"
  result: "표 1에서 Kimi-Linear-REAP-35B-A3B의 2K WikiText 구간을 16토큰마다 재저장할 때 2비트 페이로드의 초과 NLL은 Gramian 가중 +0.022, 범위만 사용 +0.030, 균일 비트 +0.167 nat/token이다. 매 토큰 4비트 재저장은 +0.034 대 범위 기준 +0.047이다."
  assumption: "선형 오차 모형에서 미래 쿼리로 읽히는 감쇠 오차의 제곱합을 관측 Gramian으로 표현한다. 대각 근사와 상태 범위로 비트를 정한다."
  endpoint: "FP32 대비 초과 NLL(nat/token), 상태 페이로드 비트, 쓰기 간격(토큰)."
  open: "한계 절에서 64토큰 간격의 모델·예산 15조합 중 4승·7동률·4패다. Qwen3.8의 일부 조건에서 단순 블록 양자화가 앞선다. 장문 자유 생성 정답률은 확인되지 않았다."
  contradicts: "동일 논문의 범위·균일 배분보다 Kimi 일부 조건에서 우세하다. 단순 쓰기 계수 기준선이 더 낮은 NLL을 보이는 표 1의 조건도 있다."

- id: "arXiv:2609.04490"
  title: "When Quantization Breaks Memory: Recurrent-State Write-Back in Low-Precision Temporal Inference"
  date: "2026-09"
  result: "그림 2c와 보충 표 S9에서 동결된 GRU의 8비트 기준 수명 RMSE는 0.20/0.22 ns다. 상태만 결정론적 4비트로 바꾸면 1.89/2.60 ns, 오차 피드백을 넣으면 0.34/0.46 ns다. LSTM에서도 4비트 쓰기 손실과 피드백에 의한 회복을 재현했다."
  assumption: "같은 체크포인트에서 상태 쓰기 방식만 개입한다. 임계값보다 작은 업데이트가 반복해서 사라지는지 추적한다."
  endpoint: "두 수명 파라미터의 RMSE(ns), 쓰기 경계 안에 갇힌 업데이트 비율(%)."
  open: "보충 표 S9에서 처음부터 4비트로 학습한 GRU에는 피드백이 오히려 RMSE를 키운다. GDN·Mamba·RWKV의 장문 생성으로 수치를 옮길 수 있는지는 확인되지 않았다."
  contradicts: "동일 고정 체크포인트의 쓰기 개입에서 상태 비트 수만으로 정확도 순서를 설명할 수 없는 사례를 보인다."

- id: "arXiv:2609.04434"
  title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models"
  date: "2026-09"
  result: "표 1의 Qwen3.5-4B에서 전체·상태만·KV만의 정확도는 키-값 검색 100%·0%·89%, 언어 따르기 97%·70%·1%다. Falcon-H1-3B에서는 각각 100%·0%·64%, 94%·79%·1%다."
  assumption: "split-prefill로 두 메모리 중 한 채널만 입력 문맥에서 이어받게 한 뒤 답을 생성한다."
  endpoint: "진단 과제 정확도(%), 입력 직후의 인과 개입."
  open: "한계 절은 채널이 행동에 미치는 효과를 측정한다고 명시한다. 장문 생성 중 생긴 토큰과 저비트 상태에서의 대체 관계는 확인되지 않았다."
  contradicts: "두 채널을 교환했을 때 같은 기능이 유지된다는 설명과 표 1이 맞지 않는다. 직접 맞붙은 비트 배분 논문은 없다."

- id: "arXiv:2608.27513"
  title: "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization"
  date: "2026-08"
  result: "표 1의 Qwen3.6-35B-A3B에서 DAMP INT8은 상태 9.9 bit/value, AIME 2026 83.82%, HMMT 55.11%다. 균일 INT8의 9.0 bit/value에서는 18.48%, 20.12%, FP32에서는 85.46%, 57.57%다."
  assumption: "감쇠가 느려 이전 오차가 오래 남는 상태 채널에 더 높은 정밀도를 부여한다. SGLang의 GDN·KDA 체크포인트 세 개로 평가했다."
  endpoint: "정답률(%), 스케일·영점 포함 상태 bit/value."
  open: "부록 F에서 INT4·NVFP4를 기본 형식으로 사용한 설정은 FP32 정확도를 회복하지 못한다. KV와의 공동 배분은 확인되지 않았다."
  contradicts: "arXiv:2609.38169 표 1에서 DAMP의 저비트 변형이 STEPQuant에 뒤진다. DAMP INT8의 원래 결과와는 모델·비트가 다르다."

- id: "arXiv:2608.14191"
  title: "KV Cache Compression Through the Lens of Transform Coding"
  date: "2026-08"
  result: "표 II의 Qwen-2.5-7B-Instruct에서 AATC는 FP16 대비 KV 압축 5.82배, RULER 32K 0.715, GSM8K 0.822다. 분산만 쓰는 AATC는 동일 압축률에서 0.690, 0.824다. KVQuant는 5.91배에서 0.643, 0.801이다."
  assumption: "쿼리와 출력 투영에 따른 어텐션 출력 오차를 근사하고 채널별 역 워터필링으로 비트를 배분한다. 이론은 토큰 독립성을 가정한다."
  endpoint: "KV 압축 배율, RULER·GSM8K 점수(0–1). 부록 A-B의 MATH-500은 최대 2,048 새 토큰."
  open: "§VII는 전용 CUDA 구현과 토큰 의존성을 다룬 보장이 아직 없다고 밝힌다. 분산 기준선 대비 이득은 과제마다 방향이 다르다."
  contradicts: "같은 5.82배에서 출력 민감도 가중은 Qwen RULER 32K를 개선했지만 GSM8K에서는 분산 기준선이 근소하게 높다."

- id: "arXiv:2605.06675"
  title: "RateQuant: Optimal Mixed-Precision KV Cache Quantization via Rate-Distortion Theory"
  date: "2026-05"
  result: "표 1에서 Qwen3-8B의 TurboQuant 평균 3.5비트 WikiText-2 perplexity는 균일 10.00, RateQuant 9.72, FP16 9.53이다. 부록 비교표의 같은 명목 비트 층별 배분은 9.85다."
  assumption: "§3은 KV 헤드별 왜곡을 지수형으로 맞추고, 길이 512의 보정 시퀀스 16개에서 얻은 손실 기울기 제곱으로 가중해 정적 비트표를 계산한다."
  endpoint: "WikiText-2 perplexity, 평균 KV 비트 폭."
  open: "부록 O의 헤드 독립 가정과 모든 토큰 위치에 동일한 헤드 비트표가 적용된다. 하이브리드 상태와의 교차 민감도 및 장문 생성 중 재배분은 확인되지 않았다."
  contradicts: "해당 설정에서 균일·층별 배분을 앞선다. 생성 길이에 따라 KV 정밀도를 낮추는 정책과의 장문 실측 메모리 동등 비교는 확인되지 않았다."
```