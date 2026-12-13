```first_pass
first_pass:
- question: "고정된 피크 메모리에서 출력이 길어질 때, 순환 상태가 만든 쿼리 오차와 KV 키 오차를 함께 평가해 정밀도를 재배분하면, 두 오차를 따로 평가하는 최선의 정책보다 긴 추론 정답률을 2%p 이상 높이면서 장문 검색 성능을 유지할 수 있는가?"
  source: "하이브리드 frontier 1행과 2행. arXiv:2611.38968 §7.1은 Qwen3.5-4B의 KV4/S6에서 교사 강제 NLL의 교차 효과가 +0.003 nats라고 보고하고, §8은 KV 비트를 먼저 줄이라고 권한다. arXiv:2611.01909 Fig. 1b에서는 사전에 저장된 KV가 같아도 순환 블록의 출력을 이식하면 검색 대상이 97–99% 바뀌었다. arXiv:2610.19605 §4.2와 Appendix C는 프리필에서 구한 쿼리·키 채널 쌍의 중요도를 디코딩에 재사용할 수 있음을 보였다. 세 결과를 함께 보면, 저비트 상태가 만든 쿼리 변화가 어느 키의 정밀도를 지켜야 하는지 바꿀 수 있다는 검증 가능한 예측이 나온다. 가장 가까운 기존 시도는 길이에 따라 최선의 정적 조합이 달라진 E-0108이다."
  rival: "arXiv:2611.38968의 분리 배분과 frontier 2행의 GGA+PW가 가장 강한 대조다. KV 쪽에는 길이가 늘수록 정밀도를 낮추는 PM-KVQ를 쓴다. 분리 배분의 예측은 같은 접두사와 바이트 예산에서, 상태 조건을 바꿔도 KV 정밀도를 높일 때 얻는 이득의 순위가 대체로 유지된다는 것이다. 경쟁 예측은 상태 때문에 생긴 쿼리 오차와 키 오차가 같은 후보의 점수 차이를 함께 줄이는 경우, 각각의 오차 크기가 비슷해도 어느 쪽에 바이트를 써야 하는지가 뒤집힌다는 것이다."
  test: "먼저 W4 AWQ 고정 Qwen3.5-4B에서 자연 생성한 동일한 접두사를 재생한다. 한 어텐션 층에서만 FP32 또는 GGA+PW 상태에서 얻은 쿼리와 고정밀 또는 저비트 캐시 키를 2×2로 교차하고, V와 나머지 활성값을 고정한다. 같은 후보 쌍의 점수 차이와 다음 토큰 분포를 읽어, 개별 오차의 합과 실제 교차 결과가 같은 예산 내 배분의 순위를 다르게 매기는지 확인한다. 기준 정책이 고정밀 참조에서 맞힌 문제를 얼마나 잃는지 먼저 측정하고, PN-Mix식 키 보호를 추가한 대조로 그 손실이 해소되는지도 확인한다. 배분 순위가 바뀌면 별도 보정 자료에서 결합 점수 차이의 손실을 추정하고, 디코딩 중 KV 페이지와 상태 헤드의 정밀도를 함께 선택하는 정책을 고정한다. 같은 후보·보정량을 쓰는 분리 정책, 최선의 정적 KV×상태 조합, KIVI g128 및 PM-KVQ를 각각 최선의 적격 상태 설정과 결합한 정책과 비교한다. 배치·입력·16,384 토큰 생성 상한·연산과 지연 허용량을 맞추고, packed 엔진에서 스케일·최근 KV·PW 큐·변환 임시 공간까지 포함한 피크 바이트를 같은 상한에 맞춘다. 새 Suite v1 MATH 문항의 짝지은 채점에서 상한 도달은 오답으로 처리한다. 가장 강한 대조보다 2%p 이상 높고 차이의 짝지은 95% 신뢰구간 하한이 0을 넘으며, RULER-hard의 과제별·길이별 성능이 사전 기준을 충족하면 공동 정책을 택한다. 신뢰구간이 2%p 개선을 배제하거나 검색 기준을 어기면 기존 정책을 택한다. 그 사이의 결과는 미결로 둔다. 2%p는 이번 제안에서 택한 최소 개선 폭이다."
```

```searches
searches:
- query: "after:2026-12-09 \"KV cache\" \"query\" \"quantization\" hybrid error attention logits arxiv decoding"
  where: "웹 검색, arXiv 원문 확인"
  hits: ["arXiv:2612.16389 Trans-KV: Geometry-Decoupled Dual-Regime Streaming Quantization for Heterogeneous Long-Context KV Caches"]
  open: "12월 9일 갱신 이후 확인한 Trans-KV는 키와 값의 표현을 함께 고른다. 순환 상태 정밀도가 KV의 추가 정밀도 가치를 바꾸는지, 그 효과가 장출력 정답률을 바꾸는지는 열린 비교다."
- query: "arXiv cache quantization query perturbation joint query key quantization bilinear error Qwen hybrid recurrent state PN-Mix Dual-QK"
  where: "웹 검색, arXiv 원문 확인"
  hits: ["arXiv:2610.19605 PN-Mix: Pair-Norm Guided Mixed-Precision Key Cache Quantization for Efficient Long-Output LLM Inference", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"]
  open: "프리필 쿼리로 고른 키 정밀도 배분이 저비트 순환 상태에서도 같은 순위를 유지하는지는 두 연구에서 확인되지 않았다."
- query: "\"Local Affine Quantization for KV Caches\" Shah Kukkala arXiv"
  where: "웹 검색, arXiv §4.2 및 Table 36 확인"
  hits: ["arXiv:2612.03029 Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error"]
  open: "키 양자화만으로도 상대 로짓 오차가 생길 수 있다는 대조다. 상태 정밀도를 교차하는 실험은 없다."
refs:
- {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968v1", checked: "2026-12-13"}
- {id: "arXiv:2611.01909", title: "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", url: "https://arxiv.org/html/2611.01909v1", checked: "2026-12-13"}
- {id: "arXiv:2610.19605", title: "PN-Mix: Pair-Norm Guided Mixed-Precision Key Cache Quantization for Efficient Long-Output LLM Inference", url: "https://arxiv.org/html/2610.19605v1", checked: "2026-12-13"}
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931v1", checked: "2026-12-13"}
- {id: "arXiv:2505.18610", title: "PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs", url: "https://arxiv.org/abs/2505.18610", checked: "2026-12-13"}
- {id: "arXiv:2612.16389", title: "Trans-KV: Geometry-Decoupled Dual-Regime Streaming Quantization for Heterogeneous Long-Context KV Caches", url: "https://arxiv.org/html/2612.16389v1", checked: "2026-12-13"}
- {id: "arXiv:2612.03029", title: "Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error", url: "https://arxiv.org/html/2612.03029v1", checked: "2026-12-13"}
papers:
- id: "arXiv:2612.03029"
  title: "Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error"
  date: "2026-12"
  result: "Qwen2.5-1.5B의 전층 4비트 KV에서 위치별 키 편향을 빼고 양자화한 뒤 되돌리자 WikiText NLL이 9.1162에서 2.2135 nats/token으로 내려갔다. FP16은 2.1986이었다."
  assumption: "채널들이 양자화 범위를 공유하면 위치 전반에 공통적인 키 오프셋도 반올림을 거쳐 위치별 상대 로짓 오차를 만들 수 있다."
  endpoint: "8개 모델의 KV 민감도를 조사하고, Qwen2.5와 StableLM에서 키 표현 개입 후 WikiText 및 PG19의 교사 강제 NLL을 측정했다."
  open: "활성 순환 상태가 만드는 쿼리 오차와 키 오차를 함께 바꾸는 실험, 장출력 정답률, 공동 피크 메모리 배분."
  contradicts: ""
```