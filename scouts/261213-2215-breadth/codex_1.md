```first_pass
first_pass:
- question: "고정 메모리에서 긴 추론을 생성할 때, 저비트 KV 조회가 후속 반복 상태에 남기는 오차 때문에 활성 상태를 FP32로 보호하는 배분보다 KV에 더 많은 바이트를 주는 배분이 자연 종료 정답률을 최소 2%p 높일 수 있는가?"
  source: "하이브리드 frontier 1행(공동 양자화)과 2행(장출력 배분). arXiv:2611.38968 §4.2는 저비트 KV를 읽은 은닉 표현이 후속 Gated DeltaNet 층에 입력된다고 명시한다. §6.6의 Qwen3.5-4B GSM8K 4K 실험에서는 KV4가 59.5%, 기준이 60.0%, 오류 피드백 없는 8비트 상태가 34.5%였다. §8은 이 결과를 바탕으로 상태를 우선 보호한다. 12월 10일자 Trans-KV는 현재 조회 오차를 크게 줄였지만, 그 오차가 후속 반복 상태에 남는지는 시험하지 않았다."
  rival: "arXiv:2611.38968 §6.6·§8의 상태 우선 보호 설명과 StateTier의 활성 상태 반올림 대조가 가장 강하다. 이 설명이 긴 출력에서도 배분을 결정한다면, FP32로 상태를 갱신한 두 가지 실행에서 이후 토큰과 KV를 같게 맞춘 뒤에는 앞서 저비트 KV를 읽은 이력만으로 자연 종료 정답률이 실질적으로 떨어지지 않아야 한다. 반대로 KV 조회 오차가 상태에 남는다면, 같은 KV로 돌아온 뒤에도 저비트 조회를 거친 상태에서 정답 종료가 줄어든다."
  test: "고정 W4 Qwen3.5-4B에서 새 MATH·ZebraLogic 문항마다 동일한 생성 접두사를 한 번 재생한다. 짧은 구간 동안 한 어텐션 층의 과거 KV 읽기만 BF16과 KIVI g128 저비트로 달리하고, 입력 토큰과 새 KV 행을 공유하며 두 분기의 상태 갱신은 FP32로 둔다. 구간 끝에서 동일한 BF16 KV와 합성곱 캐시에 후속 GDN 상태 행렬만 각각 이식한 뒤, 같은 샘플링 조건으로 16,384 토큰까지 자연 생성한다. 문항별 정답 종료, 상한 도달, 생성 토큰 수, 정답·종료 토큰 로짓을 비교하고 어텐션보다 앞선 GDN 행렬 교환을 음성 대조로 둔다. 저비트 조회를 거친 행렬만 정답 종료를 떨어뜨리면 KV에서 상태로 이어지는 경로를 지지한다. 신뢰구간이 2%p 손실을 배제하면 이 경로를 근거로 KV 예산을 늘릴 이유가 약해진다. 실제 배분은 별도로 판정한다. 먼저 최강 대조군이 BF16 KV·FP32 상태 기준보다 장출력에서 유의미하게 낮은지 확인한 뒤, GGA+PW 상태에서 확보한 바이트를 해당 KV 층에 쓰는 배분을 최선의 정적 셀, FP32 상태+PM-KVQ, GGA+PW+PM-KVQ 및 예산에 들어오는 공개 공동 레시피와 비교한다. 같은 배치·길이·GPU에서 임시 버퍼까지 포함한 실측 피크와 처리량을 맞춘다. 새 배분은 최강 대조군보다 자연 종료 정답률이 2%p 이상 높고 대응 차이의 신뢰구간 하한이 양수이며 HELMET·RULER-hard에서 손실이 없을 때 채택한다. 그 외에는 현 배분을 유지한다. 2%p는 이번 제안의 판정 기준이다."
```

```searches
searches:
- query: '"hybrid" "KV cache quantization" "downstream recurrent state" "Gated DeltaNet" after:2026-12-09 before:2026-12-14'
  where: "웹 검색과 arXiv"
  hits: ["arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", "arXiv:2612.08134 Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache"]
  open: "공동 양자화 논문은 경로를 명시한다. 시각 논문은 입력 직후 캐시를 한 번 개입한다. 긴 생성 중 KV 읽기 오차가 해당 읽기를 복원한 뒤에도 상태에 남는지를 직접 판정한 후속 연구는 찾지 못했다."
- query: '"Gated DeltaNet" "KV cache" "quantization" "downstream" "recurrent state" attention error attribution persistent'
  where: "논문 전문 검색과 arXiv"
  hits: ["arXiv:2610.15139 When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", "arXiv:2612.07603 Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving"]
  open: "두 연구 모두 반복 상태 자체의 재양자화가 만드는 오차를 분리했다. FP32로 갱신하는 상태에 저비트 KV 읽기의 영향이 남는지는 비교하지 않았다."
- query: '"hybrid" "KV cache" "recurrent state" "attention output" "ablation" decode long reasoning Qwen quantization'
  where: "논문 전문 검색과 arXiv"
  hits: ["arXiv:2609.04434 What Attention Recalls and Recurrence Controls in Hybrid Language Models", "arXiv:2610.05685 Spend Bytes on Breadth: Precision-Count Trade-offs for Decode-Time KV Compression in Long Chain-of-Thought Reasoning"]
  open: "캐시 교차 이식은 짧은 회상과 응답 방식의 기능 분리를 보였다. 장출력 연구는 KV 토큰 수와 정밀도 사이의 선택을 검증했다. 두 결과 모두 생성 중 KV에서 반복 상태로 전달되는 오차를 직접 검증하지 않았다."
- query: '"hybrid" "KV cache" "recurrent state" "attention output" "causal" after:2026-12-09 before:2026-12-14'
  where: "웹 검색 후 arXiv 원문 확인"
  hits: ["arXiv:2612.15818 Healing Unlocks Deep Cross-Layer KV Cache Compression", "arXiv:2612.16389 Trans-KV: Geometry-Decoupled Dual-Regime Streaming Quantization for Heterogeneous Long-Context KV Caches"]
  open: "갱신일 이후 확인한 Trans-KV는 Gemma-4의 현재 어텐션 출력과 문서 과제를 개선했다. Healing은 공동 상태 배분 없이 KV를 층 간 공유했고 단일 생성 속도 비용을 보고했다. 둘 다 이 고정 메모리 하이브리드 비교를 해결하지 않는다."
refs:
- {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968v1", checked: "2026-12-13"}
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", url: "https://arxiv.org/html/2612.07603v1", checked: "2026-12-13"}
- {id: "arXiv:2610.15139", title: "When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", url: "https://arxiv.org/abs/2610.15139", checked: "2026-12-13"}
- {id: "arXiv:2609.04434", title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models", url: "https://arxiv.org/html/2609.04434v1", checked: "2026-12-13"}
- {id: "arXiv:2610.05685", title: "Spend Bytes on Breadth: Precision-Count Trade-offs for Decode-Time KV Compression in Long Chain-of-Thought Reasoning", url: "https://arxiv.org/abs/2610.05685", checked: "2026-12-13"}
- {id: "arXiv:2612.08134", title: "Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache", url: "https://arxiv.org/abs/2612.08134", checked: "2026-12-13"}
- {id: "arXiv:2612.16389", title: "Trans-KV: Geometry-Decoupled Dual-Regime Streaming Quantization for Heterogeneous Long-Context KV Caches", url: "https://arxiv.org/html/2612.16389v1", checked: "2026-12-13"}
- {id: "arXiv:2612.15818", title: "Healing Unlocks Deep Cross-Layer KV Cache Compression", url: "https://arxiv.org/abs/2612.15818", checked: "2026-12-13"}
papers:
- {id: "arXiv:2610.15139", title: "When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", date: "2026-10", result: "정밀 참조에서 가져온 스케일을 쓰면 상태 노름 폭증이 사라졌지만 5.4 nats 손실 중 1.8 nats만 회복했다.", assumption: "양자화된 상태에서 매번 산출한 스케일이 다음 상태 오차에 영향을 준다.", endpoint: "반복 갱신 중 상태 노름, 언어 모델 손실, 합성 회상.", open: "활성 상태 저장이 FP32일 때 KV 조회가 주입한 오차의 영향.", contradicts: ""}
- {id: "arXiv:2609.04434", title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models", date: "2026-09", result: "Qwen3.5와 Falcon-H1에서 KV만 남기면 정확 회상 점수의 64–98%를 보존했고, 반복 상태만 남기면 정확 회상은 0이었다. 반복 상태만 남겨도 언어 지시 점수의 약 70–80%가 유지됐다.", assumption: "프리필 뒤 두 캐시를 제거하거나 교차하면 어떤 캐시가 후속 응답을 좌우하는지 판별할 수 있다.", endpoint: "합성 사전·목록 회상, 언어 지시와 페르소나.", open: "생성 중 조회 오차가 상태 갱신을 통해 자연 종료에 미치는 영향.", contradicts: ""}
- {id: "arXiv:2610.05685", title: "Spend Bytes on Breadth: Precision-Count Trade-offs for Decode-Time KV Compression in Long Chain-of-Thought Reasoning", date: "2026-10", result: "BreadthKV가 퇴출 단독 방식보다 18개 비교 중 17개에서 앞섰다. 가장 작은 예산의 Qwen3-8B AIME에서 상한 도달률이 91%에서 40%로 줄었다.", assumption: "일부 토큰을 고정밀로 남기는 것보다 더 많은 토큰을 저정밀로 남기는 편이 긴 추론에 유리할 수 있다.", endpoint: "수학·과학 정답률, 생성 길이와 상한 도달률, KV 예산.", open: "반복 상태까지 같은 예산을 공유하는 하이브리드에서의 배분 순위.", contradicts: ""}
- {id: "arXiv:2612.15818", title: "Healing Unlocks Deep Cross-Layer KV Cache Compression", date: "2026-12", result: "세 모델의 평균 LongBench 점수를 27배 압축에서 97.7%, 47배에서 96.9% 유지했다. 생성은 1.6–2.3배 느렸고 30배 이상에서 다중 문서 검색 정확도가 3–14%p 하락했다.", assumption: "모델 가중치를 고정하고 학습한 층 공유 잠재 표현으로 각 층의 KV를 읽을 때 복원할 수 있다.", endpoint: "LongBench 점수 보존율, 다중 문서 검색, 생성 속도.", open: "활성 반복 상태와 공유하는 실측 피크에서 장출력 정답률을 개선하는지 여부.", contradicts: ""}
```