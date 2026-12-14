두 후보 모두 **연구 가치가 높지만 현재 설계는 REJECT**입니다. K1은 고정 배분이 더 좋은 상황에서도 승리할 수 있습니다. K2는 재구성 없이 더 높은 정확도를 얻는 기존 배분법을 비교에서 빠뜨렸습니다. 두 질문 모두 기존 연구가 해결한 것으로 판정하지 않았습니다.

```gate
gate:
- id: K1
  verdict: REJECT
  class: strong
  pattern: strawman-rival
  parent: ""
  missing: ""
  searched: "2026-12-14 재사용 — hybrid recurrent state KV cache joint allocation, precision history, Qwen3.5, long decode / Lost in Rounding stochastic rounding recurrent state linear attention long generation. 2026-12-14 추가 검색 — Gated DeltaNet joint KV state allocation trace divergence JSD per head long decode December 2026. HISTORY, experiments/index, claims_index, graveyard, outcomes, literature에서 joint KV/state, state head, late switch, long-horizon JSD, PK432, S20, E-0111/0117/0118/0121, G-0171 검색."
  nearest: "arXiv:2611.38968 §§4.4, 8, 결론 https://arxiv.org/html/2611.38968v1 ; arXiv:2610.39931 §4.2.3, Tables 7–8 https://arxiv.org/html/2610.39931v1 ; arXiv:2505.18610 §3.1, Fig. 1 https://arxiv.org/html/2505.18610v1 ; C-0163/G-0171 E-0097 audited kill, E-0111 kill(미검토), E-0117 feasibility, E-0118 미검토 탐색, E-0121 p1 진행 중."
  shown: "HybridQuant의 4B GSM8K 200문항에서 KV4+S6+오차 피드백은 55.5%, BF16은 60.0%다. 512토큰 보고 비용 13.6MB에 살아 있는 잔차 약 25.2MB를 더해야 한다. §8은 장문에서 KV 우선 압축을 권하지만 KV2로 내리기 전에는 오차 피드백을 유지한 상태 압축도 권한다. 따라서 PK가 모든 상한에서 최선이라는 예측까지 논문이 보장하지 않는다. GGA+PW는 4B 장문 추론에서 5.784비트로 69.83%, STEP+PW는 5.790비트로 63.67%였다. PM-KVQ는 길이에 따라 KV 정밀도를 낮추고 블록별로 배분한다. 어느 쪽도 제안한 공동 선택을 검증하지 않았다. E-0097의 KV 전용 장문 dNLL 선택은 400문항에서 기존 선택과 71.8%로 같았다. G-0171의 재개 조건 중 배분별 차이가 잡음보다 큰 구간은 E-0118의 일부 상태 배분에서 관찰됐다. E-0118 p6은 동일 개발 문항의 41개 설정을 대상으로 한 결과다. E-0121은 공동 배분 격자를 측정 중이다."
  open: "비벤치마크 장문 점수로 고른 상한별 계획이 독립 문항에서 최선의 단일 계획과 상한별 고정 KV×상태 조합, 발표된 방법을 같은 메모리에서 이기는가. 기존 격자 측정은 이 선택 규칙의 성능을 결정하지 않는다."
  reason: "현재 WIN은 PK 대비 우위와 발표 방법 대비 1%p 비열등성만 요구한다. 예를 들어 두 상한에서 PK 65%, 발표 방법 최고 69%, 검색 73%, 고정 S20 76%이고 필요한 신뢰한계와 긴 입력 조건을 충족하면 WIN이다. 이 경우 고정 S20을 선택해야 한다. S20을 부차 비교로 두면 표를 채택하는 주판정과 실제 배포 결정이 충돌한다. KILL도 검색이 PK와 비슷하더라도 S20이나 SPK가 PK보다 좋을 가능성을 배제하지 못한다. 반면 E-0118에서 112MB의 S20 73.9%와 S50 58.3% 차이는 상태 배분의 실질적 가치를 뒷받침한다. 600문항의 예상 동시 반폭 3.3–3.8%p는 고정안과의 1%p 차이를 판별한다는 보장이 없다. 해당 비교의 문항별 자료와 길이 구간별 잔여 문항 수는 missing in packet이다. 제시한 764초 기준 41개 설정의 전이 확인만 약 8.7 GPU-h이며 3 GPU-h가 아니다. 36개 설정의 60개 추적 채점은 약 3.8 GPU-h다. 이 계산만으로 64 GPU-h 초과를 단정할 수 없다."
  contribution: "성공하면 장문 추론에서 KV와 활성 상태의 메모리 배분을 상한별로 결정하는 검색법을 채택할 근거가 생기며, 유효한 실패는 해당 상한군에서 단일 배분 대신 장문 점수 기반 검색에 비용을 쓸 이유를 없앤다."
  repair: "최선의 단일 계획과 상한별 최선의 고정 조합을 주판정에 넣고 발표 방법과의 우위도 D1 기준으로 판정하라. HybridQuant의 상태 압축+잔차 유지 처방은 잔차를 포함해 적격성을 계산하라. 표 채택, 단일 계획 채택, PK 유지의 조건을 분리하라. D-009에 따라 실제 허용 후보 집합에서 단일 계획 대비 상한별 선택의 사후 최대 이득을 먼저 계산하라. 비벤치마크 채점 전이의 통과 여부를 MATH 개발 정답이나 개발 추적의 선택 결과에 의존시키지 말고, 요청 시점에 알 수 있는 정보로 표의 행을 정하라. 실제 경쟁 조합의 문항별 차이로 정밀도와 전체 비용을 다시 계산하고 ZebraLogic과 HELMET/RULER-hard를 포함하라."
  accept_if: ""
  design: ""
- id: K2
  verdict: REJECT
  class: strong
  pattern: strawman-rival
  parent: ""
  missing: ""
  searched: "2026-12-14 재사용 — arxiv Gated DeltaNet replay recurrent state quantization checkpoint precision suffix ReplaySSM delayed write PACE dynamic KV December 2026 after:2026-12-09 / hybrid recurrent state KV cache joint allocation, precision history, Qwen3.5, long decode. 2026-12-14 추가 검색 — Gated DeltaNet suffix reconstruction quantized KV mid decode state refresh after:2026-12-13. HISTORY, experiments/index, claims_index, graveyard, outcomes, literature에서 ReplaySSM, Tail-Replay, state rebuild/reconstruct/refresh/replay, late switch, S20, E-0111/0118/0121 검색."
  nearest: "arXiv:2608.30310v2 §§3–4, 식 2, Table 1 https://arxiv.org/html/2608.30310v2 ; arXiv:2610.13778 Algorithm 4 및 GDN 부록 식 8 https://arxiv.org/html/2610.13778v1 ; NVIDIA ReplaySSM 구현 설명 https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding ; arXiv:2505.18610 §3, Fig. 1 https://arxiv.org/html/2505.18610v1 ; E-0111 kill(미검토), E-0118 미검토 탐색, E-0121 p1 진행 중."
  shown: "Tail-Replay는 정확한 attention KV와 각 attention 층의 출력 은닉값을 저장한다. 그룹마다 상태를 0에서 시작해 저장한 은닉값을 재생한다. 4B에서 5% 재생으로 원래 LongBench 점수의 98.9%, RULER의 99.9%를 유지했다. 토큰 ID와 압축 KV만으로 재계산하는 이번 방식에는 같은 입력이 보장되지 않는다. ReplaySSM의 GDN 구현은 고정밀 체크포인트와 원래 입력을 보관하고 갱신 시 보정값을 다시 계산한다. 배치 256에서 네 모델의 일반 디코딩이 vLLM 대비 1.20–1.47배 빨랐다. E-0111은 144.83MB에서 정밀도 전환이 PK 대비 +0.4%p였고 95% 구간은 −2.0~+2.8%p였다. 해당 실험은 과거 상태를 재구성하지 않았다. E-0118의 112MB S20 73.9%, 160MB S30 83.1%는 지속 배분의 개발 성적이다."
  open: "같은 요청에서 KV를 처음 낮출 때 압축 KV와 토큰만으로 활성 상태를 한 번 재구성하면, 같은 최고 메모리와 지연 한도에서 가장 좋은 지속 배분보다 두 상한 모두 정답률이 3%p 넘게 좋아지는가."
  reason: "재구성 없는 대조군은 progressive KIVI와 일부 상태 설정으로 제한된다. PM-KVQ의 블록별 KV 배분과 상한별 최선의 고정 KV×상태 조합은 빠져 있다. 예를 들어 112/160MB에서 잠근 대조군이 74/83%, 재구성이 80/89%, 같은 상한과 지연을 지키는 PM-KVQ 기반 지속 배분이 81/90%라면, 제안한 동시 반폭 2.5%p에서도 재구성이 WIN을 얻지만 지속 배분을 선택해야 한다. 재구성만 끈 대조군으로는 이 경우를 배제할 수 없다. 이 선택은 일시적 작업 공간과 중단 시간을 감수할지를 바꾸므로 가치가 높다. 별도로 2,000개 독립 문항과 20% 불일치는 미확인이다. 세 방법과 두 상한의 196.6M 토큰은 6,000 tok/s에서 9.1 GPU-h라는 계산이 맞지만 CHARTER의 현재 상태 처리량은 3.5–3.8K다. 이는 목표 처리량 미달 기록이며 새 방법의 불가능성 증명은 아니다. 전체 적격 대조군의 비용과 문항별 자료는 missing in packet이다."
  contribution: "성공하면 하이브리드 추론 엔진이 상태 정밀도에 계속 메모리를 쓰는 대신 KV 압축 시점에 한 번 상태를 재구성할 근거가 생기며, 유효한 실패는 4B W4의 112·160MB 조건에서 해당 재구성 방식에 투자할 이유를 없앤다."
  repair: "PM-KVQ와 상한별 최선의 고정 KV×상태 조합을 포함해 재구성 없는 최강 배분을 정하고, 기존 대조군과 같은 비용 조건을 적용하라. 비벤치마크 자료로 선택을 잠가라. Tail-Replay의 저장 은닉값을 생략하는 경우 초기 상태와 합성곱 이력, 압축 KV에서의 재계산 절차를 고정하고 실제 사용한 버퍼를 모두 계산하라. 이후 두 상한에서 최고 메모리, 중단 지연, 6,000 tok/s를 함께 충족하는지 제안한 소규모 측정으로 확인하라. 적격 문항 수와 새 대조군에 대한 문항별 불일치로 동시 구간 및 64 GPU-h 내 전체 비용을 산출하라."
  accept_if: ""
  design: ""
```