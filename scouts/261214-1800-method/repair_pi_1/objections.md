# Objections to K1 (Codex value gate, round 1, verbatim)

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
