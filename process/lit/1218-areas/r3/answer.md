2026-12-18까지 검색해 문헌 지도에 추가할 12편을 확인했다. 두 지정 논문 중 2612.13272는 8 KiB BF16 상태를 맞춘 MultiWOZ 파생 실험에서 8회 수정 후 두 세계 모두의 성공률이 Exact-Diff 73.2%, 가장 강한 학습 비교군 36.5%였다고 보고한다. 2612.11997은 가중치 압축 후 반복에 빠진 1,508개 생성 중 32K 토큰까지 연장해 종료한 사례가 16개였다고 보고한다. GDN 상태 정밀도만 바꾼 실험에서는 Qwen3.5-9B의 32K 상한 도달 건수가 FP32 118건에서 BF16 최근접 반올림 223건으로 증가했고, 같은 BF16 폭의 확률적 반올림으로 정확도가 회복됐다. [수정 간섭 §3.4, 표 4](https://arxiv.org/html/2612.13272v1) · [장문 생성 실패 §§4–6](https://arxiv.org/html/2612.11997v1) · [상태 반올림 §§4–6](https://arxiv.org/html/2611.12127v1)

검토한 문헌에서 **같은 풀이 접두사를 공유하는 두 분기에서 재귀 상태만 양자화하고, 정답→오답과 오답→정답을 각각 집계한 장문 생성 실험**은 확인하지 못했다. 가장 가까운 연구들은 명시적 사실 수정, 재귀 상태 정밀도에 따른 생성 종료, 무압축 모델의 자기수정 전이를 각각 측정한다. 아래의 대조 결과는 각 논문의 측정 조건을 따른다. 코드는 공개 페이지에서 확인했으며 수치는 논문 보고값이다. [두 세계 실험](https://arxiv.org/html/2612.13272v1) · [재귀 상태 정밀도 실험](https://arxiv.org/html/2611.12127v1) · [자기수정 전이 실험](https://arxiv.org/html/2609.35832v1)

```searches
searches:
- {query: '"2612.13272" OR "2612.11997" arxiv', where: '웹 검색 및 arXiv 원문', hits: ['arXiv:2612.13272 Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory', 'arXiv:2612.11997 How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination'], open: '수정 간섭과 생성 실패를 같은 GDN 저비트 상태 실험에서 측정한 결과는 확인하지 못함.'}
- {query: 'arXiv recurrent state quantization Gated DeltaNet Qwen3.5 long reasoning 2026 state GGA PW', where: '웹 검색, arXiv 원문, StateQuant 및 GPTQModel 공개 코드 문서', hits: ['arXiv:2612.02307 Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual', 'arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs', 'arXiv:2610.39931 Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows', 'arXiv:2609.38166 LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization'], open: '고정 W4에서 실측 메모리를 맞춘 자기수정 전이 비교는 확인하지 못함.'}
- {query: 'Nazari recurrent state quantization stochastic rounding INT8 Qwen3.5 Nemotron arxiv 2026', where: '웹 검색 및 arXiv 원문, 2611.12127 인용 추적', hits: ['arXiv:2612.07603 Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving', 'arXiv:2611.12127 Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer', 'arXiv:2611.01864 Quantizing Recurrent Language Models Is Easier Than You Think'], open: '스냅샷 1회 양자화, 매 토큰 반올림, 반올림 방식의 효과를 서로 다른 실험이 측정함.'}
- {query: 'arxiv 2026 self correction revision correct to incorrect chain of thought compression long reasoning paired counterfactual', where: '웹 검색 및 arXiv 원문', hits: ['arXiv:2609.36526 Adapting Context Compression for Long-Horizon Agents with Counterfactual Continuations', 'arXiv:2609.35832 When Should LLMs Trust Their Own Revisions? A Risk-Aware Study of Intrinsic Self-Correction'], open: '복원 가능한 에이전트 환경의 문맥 압축 및 외부 피드백 없는 답안 수정 결과. GDN 상태 비트 개입은 미측정.'}
- {query: 'site:openreview.net OR site:aclanthology.org 2026 intrinsic self correction correct to incorrect revision reasoning correct answer damage', where: 'OpenReview 및 ACL Anthology 웹 검색', hits: [], open: '관련 학회 결과를 선별 검색. 아래 수치의 출처는 원문 비교를 확인한 arXiv 논문.'}
- {query: '2612.13272 §6 → Gated DeltaNet-2; 원문 Table 1, perplexity, retrieval', where: 'arXiv 인용 추적 및 원문 검색', hits: ['arXiv:2605.22791 Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention'], open: '분리 게이트의 일반 다회 수정 용량은 미해결.'}
- {query: 'site:arxiv.org December 2026 delta rule "revision" "recurrent state" self correction compression 2612 after December 8 paired world', where: '웹 검색, 2026-12-18', hits: [], open: '이 검색에서 12월 8일 이후의 추가 직접 대응 논문을 찾지 못함.'}
refs:
- {id: 'arXiv:2612.13272', title: 'Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory', url: 'https://arxiv.org/html/2612.13272v1', checked: '2026-12-18'}
- {id: 'arXiv:2612.11997', title: 'How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination', url: 'https://arxiv.org/html/2612.11997v1', checked: '2026-12-18'}
- {id: 'arXiv:2612.07603', title: 'Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving', url: 'https://arxiv.org/html/2612.07603v1', checked: '2026-12-18'}
- {id: 'arXiv:2612.02307', title: 'Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual', url: 'https://arxiv.org/html/2612.02307v1', checked: '2026-12-18'}
- {id: 'arXiv:2611.38968', title: 'Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs', url: 'https://arxiv.org/html/2611.38968v1', checked: '2026-12-18'}
- {id: 'arXiv:2611.12127', title: 'Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer', url: 'https://arxiv.org/html/2611.12127v1', checked: '2026-12-18'}
- {id: 'arXiv:2611.01864', title: 'Quantizing Recurrent Language Models Is Easier Than You Think', url: 'https://arxiv.org/html/2611.01864v1', checked: '2026-12-18'}
- {id: 'arXiv:2610.39931', title: 'Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows', url: 'https://arxiv.org/html/2610.39931v1', checked: '2026-12-18'}
- {id: 'arXiv:2609.38166', title: 'LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization', url: 'https://arxiv.org/html/2609.38166v1', checked: '2026-12-18'}
- {id: 'arXiv:2609.36526', title: 'Adapting Context Compression for Long-Horizon Agents with Counterfactual Continuations', url: 'https://arxiv.org/html/2609.36526v1', checked: '2026-12-18'}
- {id: 'arXiv:2609.35832', title: 'When Should LLMs Trust Their Own Revisions? A Risk-Aware Study of Intrinsic Self-Correction', url: 'https://arxiv.org/html/2609.35832v1', checked: '2026-12-18'}
- {id: 'arXiv:2605.22791', title: 'Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention', url: 'https://arxiv.org/html/2605.22791v1', checked: '2026-12-18'}
papers:
- id: 'arXiv:2612.13272'
  title: 'Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory'
  date: '2026-12'
  result: '§3 표 1의 64개 FP32 쌍에서 양의 마진 0.05로 단일 수정 시 Exact-Diff의 E≥0.80 성공률은 90.6%, Pure Add와 시험한 Delta 갱신은 0%. §3.4 표 4의 MultiWOZ 파생 실험에서 32개 바인딩과 8회 수정 후 두 세계 Joint80은 Exact-Diff 73.2%, old+new write GDN-2 36.5%, new-only 16.7%. 48개에서는 World A Joint80이 53.9%, 가장 강한 학습 비교군인 tied old+new가 26.8%.'
  assumption: 'Exact-Diff는 안정된 키와 정확한 직전 값을 사용. 표 4는 동일한 대화·최종 사전·후보를 쓴 3시드 × 128개 스트림, 각 8 KiB BF16 상태. §4의 체크포인트 개입은 동결된 순수 GDN 1.3B 한 종.'
  endpoint: 'FP32 합성 스트림의 마진 기반 성공률 %, MultiWOZ 파생 실험의 Joint80·두 세계 Joint80 성공률 %.'
  open: '§7은 이전 값 추정 오차가 누적될 수 있음을 명시. §3.4에서 학습된 상쇄도 수정이 반복되면 저하. 분리 게이트의 일반 다회 수정 용량과 저비트 하이브리드 자유 생성에서의 전이 미확인.'
  contradicts: 'arXiv:2605.22791의 검색 성능 우위와 양립. §3.4의 동일 상태 크기 비교는 게이트 분리만으로 반복 수정의 손실을 해소한다는 해석을 제한.'
- id: 'arXiv:2612.11997'
  title: 'How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination'
  date: '2026-12'
  result: '표 1 및 §§4–6에서 강한 압축 49개 조합 중 48개에서 미종료 증가. 반복 1,508개 중 32K까지 끝난 경우 16개. 답변 강제 출력은 손실의 중앙값 20%를 회복. 원본 모델이 만든 동일 접두사에서 압축 모델의 반복률은 3–22%p 증가했고, 반복 구간 자체의 자기강화는 더 강해지지 않음.'
  assumption: '주 비교는 가중치 양자화와 프루닝. 16K 생성과 잘린 궤적의 32K 연장, 접두사 교차 재생, 실제 커널 및 FP8 KV 대조 포함.'
  endpoint: '최종 정답률, 미종료율, 정확 반복률, 쿼리당 출력 토큰.'
  open: 'Limitations 및 §5. 동일 접두사 개입은 반복 진입과 지속을 구분. GDN 상태 비트의 독립 효과와 초기 정답의 수정 손실은 미측정.'
  contradicts: '해당 조건에서 상한 부족 또는 반복 이후 자기강화만으로 실패를 설명하는 해석에 반하는 직접 대조.'
- id: 'arXiv:2612.07603'
  title: 'Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving'
  date: '2026-12'
  result: '표 1에서 Qwen3.5-9B MATH-500 zero-shot의 FP32 기준은 67.5%. StateTier는 −0.6 ±0.9%p, BF16 실행 상태는 −11.1 ±1.2%p. 모든 요청이 체크포인트에서 재개되는 조건에서 StateTier는 +0.2 ±0.8%p. 온라인 Qwen3.5-9B에서 최선의 정확 SGLang no-buffer 대비 1.2–1.3배 처리량.'
  assumption: '토큰별 실행 상태 FP32, 휴면 체크포인트 INT8, 상태와 KV가 탄력적 풀 공유. 표 수치는 v1에서 확인.'
  endpoint: '500문항 쌍별 정확도 차이와 표준오차, 온라인 처리량 배수.'
  open: '실행 상태의 요청당 크기는 FP32 한 슬롯. 활성 상태의 저비트 절감, 체크포인트 압축과 KV 배분을 고정 W4에서 결합한 장문 생성 결과 미확인.'
  contradicts: '같은 논문 표 1에서 체크포인트 1회 반올림과 매 토큰 상태 반올림의 정확도 효과가 다름. 2611.12127의 BF16 실행 상태 저하와 방향이 일치.'
- id: 'arXiv:2612.02307'
  title: 'Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual'
  date: '2026-12'
  result: '표 1과 §4.1에서 Qwen3.5-4B 배치 1의 Plane은 원래 상태 원소당 약 4.44비트, RULER 95.92와 LongBench 38.318. FP32 대비 각각 −0.04점, −0.120점. PACE-4는 96.06과 39.008. Plane은 워크스페이스를 포함해 약 5.07비트, PACE-4는 디코드 버퍼를 포함한 패킹 추정치가 약 5.03비트.'
  assumption: '공유 value 기저, 적응 잔차, INT8 계수. 체크포인트별 FineWeb 기저 보정, 4K 입력, KV와 가중치 제외. 유효 비트는 원래 FP32 상태 원소 수로 정규화.'
  endpoint: 'RULER 및 LongBench 점수, 원래 상태 원소당 저장 비트.'
  open: '§5.1은 긴 자유 생성 및 기저 보정 도메인 전이를 미확인으로 명시. PACE-4 패킹 수치는 추정이므로 실측 런타임 동률은 확인되지 않음.'
  contradicts: '같은 논문 표 1의 PACE-4가 두 입력 벤치에서 더 높은 점수. 배치 1 런타임 우열은 미확정.'
- id: 'arXiv:2611.38968'
  title: 'Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs'
  date: '2026-11'
  result: '표 1에서 Qwen3.5-4B의 KV4+S6 오류 피드백은 512토큰에서 BF16 합산 캐시의 32%, +0.044 nats, GSM8K 55.5% 대 60.0%, NIAH 100%. KV4+S8 오류 피드백의 40% 지점은 NLL −0.001 nats, NIAH 100%.'
  assumption: '가중치를 유지한 저장 시점 모의 양자화. GSM8K 200문제, thinking mode, 단일 샘플링 시드와 온도 1.0. NIAH는 4K·16K 평균.'
  endpoint: '합산 캐시 상대 바이트 %, 교사강제 NLL 변화 nats, GSM8K 및 NIAH 정확도 %.'
  open: 'Limitations 및 표 1. KV4+S8 오류 피드백의 GSM8K 항목은 미측정. 패킹 커널 실측과 16K 출력에서의 길이별 정확도 미확인.'
  contradicts: '자체 §4.2의 두 크기에서 decay half-life와 단일 레이어 민감도 순위의 상관은 −0.08 및 +0.13. 2611.01864의 헤드별 decay 배분 결과와 측정 단위가 다름.'
- id: 'arXiv:2611.12127'
  title: 'Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer'
  date: '2026-11'
  result: '§§4–6에서 Qwen3.5-9B의 32K 상한 도달은 FP32 118건, BF16 RTN 223건. 정확도 85.6%→70.8%. 같은 폭의 BF16 확률적 반올림은 주 실험에서 87.6%, lowbias32 재실험에서 85.6% 및 상한 113건을 기록. 128K 재실행으로도 정확도 격차가 남음.'
  assumption: '하이브리드 모델 6종의 상태 정밀도 개입. 확률적 반올림은 디코드에 적용하며 프리필은 RTN.'
  endpoint: '출력 토큰 길이의 기하평균 비, 상한 도달 건수, 정확도 및 LiveCodeBench pass@1 %.'
  open: '§11의 기본 Philox GDN 구현은 동일 배치 RTN 처리량의 30–60%까지 저하. 빠른 해시 재실험은 한 모델. 4–6비트와 문항별 자기수정 전이는 미확인.'
  contradicts: '같은 BF16 폭에서 효과가 회복되어 BF16 실패를 해상도 제한만으로 설명하기 어려움. 2611.01864의 INT8 반올림 비교와 방향이 일치.'
- id: 'arXiv:2611.01864'
  title: 'Quantizing Recurrent Language Models Is Easier Than You Think'
  date: '2026-11'
  result: '§4 및 그림 6에서 decay 기반 헤드 혼합 정밀도로 Qwen-3.5 5비트, Nemotron-H 5.5비트에서 GSM8K 정확도의 FP32 대비 상대 하락이 5% 미만. 더 긴 출력을 생성하는 GPQA·AIME에서 손실이 대체로 더 큼.'
  assumption: '헤드 decay로 인접 정밀도 사이를 배정. GDN·Mamba-2·KDA에서 상태 양자화 및 반올림을 비교.'
  endpoint: '유효 상태 비트, FP32 대비 정확도 상대 변화 %, 출력 토큰, 디코드 시간.'
  open: '짧은 답의 GSM8K와 RULER 결과는 긴 생성의 실패 유형별 전이를 제공하지 않음. 고정 W4 합산 메모리 비교 및 정답→오답 분해 미확인.'
  contradicts: '2611.12127의 Nemotron 세부 실험에서는 가장 느린 25%의 헤드보다 특정 decay 대역이 길이 초과를 더 많이 회복. 가장 느린 헤드 우선순위의 일반화에 한계.'
- id: 'arXiv:2610.39931'
  title: 'Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows'
  date: '2026-10'
  result: '§5의 일곱 평가에서 GGA@4+PW-S8의 Qwen3.5-4B/9B 평균은 69.83%/78.63%. STEPQuant@4 대비 +38.39/+41.21%p. 유사 저장량의 GGA@5 대비 +2.61/+0.41%p 및 평균 출력 길이 −9.91%/−10.80%.'
  assumption: '미래 예측 손실의 writeback 민감도로 헤드 비트를 할당. 최근 순수 쓰기는 FP8 벡터 쌍으로 보존한 후 저비트 역사 상태에 병합.'
  endpoint: '일곱 과제 평균 점수 %, 평균 출력 토큰 변화 %, 상태 비트.'
  open: '§6은 윈도 길이, 큐 정밀도, 병합 방식의 체계적 비교가 미완료임을 명시. 동일 가중치와 메모리에서 LeapQuant 및 수정 정확도 전이와의 직접 비교 미확인.'
  contradicts: '유사 저장량의 GGA@5 대비 결과는 최근 쓰기 보존으로 얻는 효과가 과제 평균 및 길이 모두에 나타남을 보임.'
- id: 'arXiv:2609.38166'
  title: 'LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization'
  date: '2026-09'
  result: '표 1에서 3모델×4과제 평균은 FP32 75.5%, LeapQuant 명목 8/6/4비트에서 75.5/72.4/60.4%. Qwen3.5-9B AIME는 87.9%에서 4비트 58.1%. 같은 명목 6비트의 TurboQuant 평균은 31.9%.'
  assumption: '16토큰 윈도와 FP16 보상 토큰 4개, 4비트에서는 8개. 스케일 FP32. 모델별 동일 샘플링, 3시드, vLLM/TileLang 구현.'
  endpoint: 'AIME·GPQA·LCB·MMLU-Pro 표의 정확도 %, 상태 명목 비트.'
  open: '§4.1에서 두 체크포인트의 8레이어 구성은 효율 측정 전용. 보상 버퍼를 포함한 동일 메모리에서 GGA+PW와의 직접 비교 및 수정 전이 미확인.'
  contradicts: '같은 명목 비트에서 매 토큰 재양자화 비교군보다 높음. 보상 버퍼까지 동일한 메모리로 맞춘 우위는 미확인.'
- id: 'arXiv:2609.36526'
  title: 'Adapting Context Compression for Long-Horizon Agents with Counterfactual Continuations'
  date: '2026-09'
  result: '§4 표 1의 AppWorld test-normal 168개 과제, GPT-5.6 Luna history-only 조건. PAIR/ACON-UT/무압축의 평균 성공률은 84.7/81.2/84.1%, 세 실행 모두 성공률은 79.8/70.8/78.6%, 평균 최대 입력 길이는 9.03/9.36/12.53K 토큰. Hard 성공률은 68.8/67.7/69.8%.'
  assumption: '동일 환경 체크포인트에서 압축 전후 문맥으로 분기. ACON과 동일 초기 프롬프트, 적응 과제, 후보 수와 선택 예산.'
  endpoint: '종료 시 과제 성공률 %, 3회 모두 성공한 과제 비율 %, 최대 입력 토큰.'
  open: '부록 A. 복원이 가능한 환경과 압축 전후 완주가 필요해 적응 비용이 경계 수와 잔여 실행 길이에 따라 증가. 상태 양자화 및 자기수정 전이는 미측정.'
  contradicts: '같은 설정에서 ACON-UT보다 평균 성공률이 높음. 무압축 대비 +0.6%p는 수치 차이이며 Hard에서는 무압축이 앞섬.'
- id: 'arXiv:2609.35832'
  title: 'When Should LLMs Trust Their Own Revisions? A Risk-Aware Study of Intrinsic Self-Correction'
  date: '2026-09'
  result: '§4.3. Llama-3.1-8B GSM8K 정확도는 17.44%→42.99%, 최초 정답 중 19.1%는 수정 후 오답. Qwen2.5-7B BoolQ는 80.83%→72.32%, 선택적 수정에서 86.02%. Qwen3-Coder-30B-A3B Corr2Cause에서는 선택기가 56.06%에 머물고 일괄 수정이 83.70%.'
  assumption: '외부 증거 없이 초기 답을 한 번 재검토. 오픈 가중치 모델과 세 벤치마크, 프롬프트 통제 실험은 BoolQ.'
  endpoint: '정확도 %, 최초 정답 조건부 손상률 %, 최초 오답 조건부 회복률 %.'
  open: '§6. 더 어려운 최신 벤치마크 및 교차 도메인 전이 미확인. 상태 양자화, 장문 생성, 내부 사실 수정은 미측정.'
  contradicts: '같은 논문에서 순정확도 상승과 최초 정답 손상이 공존. 선택적 수정도 Corr2Cause에서 일괄 수정의 회복을 놓침.'
- id: 'arXiv:2605.22791'
  title: 'Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention'
  date: '2026-05'
  result: '표 4에서 2K 입력 실문서 검색 과제 평균은 GDN-2 42.28%, Mamba-3 MIMO 40.11%. 표 3의 순수 재귀 구성은 간섭이 큰 S-NIAH-2의 4K 및 8K에서 선두.'
  assumption: '키 쪽 삭제 게이트와 값 쪽 쓰기 게이트 분리. 재귀 상태 크기를 맞춘 아키텍처 비교, 순수 재귀와 로컬 슬라이딩 윈도 하이브리드 포함.'
  endpoint: '검색 정확도 %, 컨텍스트 토큰 길이.'
  open: '검색 결과는 §4와 평가 부록에서 확인. 장기 수정 이력에서의 두 세계 보존 및 저비트 실행 상태 미확인.'
  contradicts: '후속 2612.13272 §3.4에서는 GDN-2를 동일 8 KiB 수정 실험의 학습 비교군으로 사용. 이전 값을 쓰기 분기에 제공해도 8회 수정에서 명시적 Exact-Diff와 격차가 남음.'
```