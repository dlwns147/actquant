```gate
gate:
- id: K1
  verdict: REJECT
  class: strong
  pattern: cannot-fail
  parent: ""
  missing: ""
  searched: "2026-12-14 기록 재사용 — progressive KV quantization, fixed byte budget, long CoT, non-termination. 2026-12-14 추가 검색 — KV cache stopping time counterfactual compression threshold reasoning progressive KV quantization split recurrent state arrival policy, action-dependent stopping compression boundary."
  nearest: "arXiv:2610.39931 §3 및 표 10 https://arxiv.org/html/2610.39931v1, arXiv:2505.18610v2 §3.1 https://arxiv.org/html/2505.18610v2. 내부 E-0111은 인덱스상 running, 감사 기록은 kill 통과. E-0118은 진행 중이며 확정 판정 없음."
  shown: "GGA+PW와 STEP+PW는 4B에서 상태 비용 5.784/5.790비트에 평균 출력 29.07K/35.15K, 정답률 69.83/63.67%였다. KV는 고정했다. PM-KVQ는 메모리가 차면 기존 KV의 정밀도를 낮춘다. E-0111의 144.83 MB에서 PK와 LS는 1,086문항×3시드에서 60.3/60.7%였다. 기존 다섯 방법의 문항별 교차검증 선택 상한도 PK 대비 −0.2pp였다. 두 초기 배분에서 한쪽만 다음 압축에 도달했을 때의 손실은 어느 비교에서도 측정하지 않았다."
  open: "배분별 도달 확률을 따로 예측하는 것이 도달 후 압축 민감도만 따로 예측하는 것보다 실제 초기 배분 선택과 정답률을 개선하는가?"
  reason: "제안한 우회 실험은 한쪽만 도달한 쌍의 압축 손실을 측정할 수 있다. 그러나 두 배분의 도달 확률이 같아도 WIN이 가능하다. 각 문항에서 공통 난수에 따라 양쪽 도달 40%, 양쪽 종료 40%, KV 우선만 도달 10%, 상태 우선만 도달 10%라고 하자. 두 배분의 도달 확률은 각각 50%다. KV 우선만 도달한 경우 절반이 압축 때문에 오답이 되고 반대쪽에서는 손실이 없으면 추정량은 +5pp다. 1,200문항에서 비영 기여율 5%라면 동시 95% 반폭은 약 1.41pp여서 WIN까지 가능하다. 도달 확률을 같게 놓고 배분별 압축 민감도만 달리하는 경쟁 설명이 성립한다. 반대로 두 방향의 손실이 상쇄되면 도달 확률이 달라도 KILL이 가능하다. 따라서 이 판정으로 검색에서 도달 확률 항을 넣거나 뺄 수 없다. 비용은 제시한 경로 기준 54.6 GPU-h와 점검 4 GPU-h로 64 이내다. 다만 새 문항 1,200개와 실제 분산은 패킷에 없다. 비영 기여율 10/20%일 때 영점 근처 동시 반폭은 2.05/2.89pp다. 기존 기록에 이 추정량의 문항별 행이 없어 실측 정밀도로 볼 수 없다."
  contribution: "같은 메모리에서 초기 KV·상태 배분이 이후 압축에 노출될 확률을 바꾼다는 점을 검색에 반영해야 하는지 결정한다. 유효한 패배라면 해당 배분과 상한에서 그 예측을 생략할 수 있다."
  repair: "동일한 후보 경로와 배분별 압축 손실 예측을 사용하는 두 검색 방법을 비교하라. 한쪽은 도달 확률을 공유하고 다른 쪽은 배분별로 예측한다. 먼저 허용된 후보 안에서 선택 개선의 사후 상한을 계산하고, 별도 문항에서 두 방법이 선택한 실제 경로의 상한 내 정답률 차이로 채택과 폐기를 결정하라. 한쪽만 도달한 쌍의 우회 손실은 보조 지표로 옮겨라. 두 상한에서 공통 경로가 실제로 가능한지도 확인해야 한다."
  accept_if: ""
  design: ""
- id: K2
  verdict: REJECT
  class: strong
  pattern: strawman-rival
  parent: ""
  missing: ""
  searched: "2026-12-13 기록 재사용 — Lost in Rounding bf16 recurrent state. 2026-12-14 기록 재사용 — LoReS recurrent state quantization github code Nazari Rusch stochastic rounding vLLM. 2026-12-14 추가 검색 — LoReS stochastic rounding INT8 GDN FP16 per head mixed precision joint KV budget github 2026, Gated DeltaNet mixed precision per-head stochastic rounding escape FP16 INT8 LoReS after:2026-12-13."
  nearest: "arXiv:2611.01864 부록 G.1 표 19·20 https://arxiv.org/html/2611.01864v1 및 공식 저장소 README의 설치·실행 예시 https://github.com/camail-official/LoReS. arXiv:2611.12127 표 3 및 lowbias32 재실험 https://arxiv.org/html/2611.12127v1. arXiv:2610.39931 §3 및 표 10. 내부 C-0151/E-0064 감사 통과 HOLD, C-0153/E-0067 및 C-0155/E-0072 parked, C-0157/E-0074 parked, E-0118 미확정."
  shown: "LoReS 표 20은 Qwen3.5-9B의 동일한 값 축 INT8에서 AIME avg@32가 RTN 54.0%, SR 79.5%임을 직접 보였다. 표 19의 GSM8K는 같은 SR에서도 INT8 값 축 96.4%, 키 축 47.8%였다. 공식 저장소에는 HF 모의 양자화와 vLLM 패킹 INT8 경로가 공개돼 있다. Lost in Rounding은 9B bf16에서 해시 SR로 정답률을 70.8%에서 85.6%로 회복했다. 내부 E-0064의 Weyl-8은 EF-8 개선분의 80%를 회복했지만 길이 상한 도달률 때문에 HOLD였다. E-0067에서는 GGA+PW 내부 Weyl이 8K에서 10pp 손해였고, E-0072에서는 균일 6비트가 무너져도 혼합 GGA+PW가 80%였다. 이 결과들은 균일 폭 실험과 혼합 배분의 결론이 달라질 수 있음을 보여준다."
  open: "W4 Qwen3.5-4B에서 실제 KV 비용을 함께 지불할 때 헤드별 SR16/SR8 배분이 공개 LoReS, GGA+PW 및 고정밀 예외 헤드를 쓰는 최선의 배분을 각각 이기는가?"
  reason: "WIN이 최선의 방법을 고르지 못한다. 두 상한 모두 기존안 60%, RTN 쌍 64%, SR안 64%, LoReS 68%이고 기존안 대비 신뢰하한이 양수라면 SR WIN과 LoReS 채택이 동시에 성립한다. RTN과 동률이어도 SR 커널을 채택한다. 또 SR16만 유익하고 SR8은 해로운 경우에도 전체 안의 승리로 SR8을 채택한다. 반대로 균일 ALL8·ALL16의 실패로 혼합 SR까지 폐기하는 사전 중단은 E-0072에서 드러난 폭 배분 효과를 놓친다. 비용에도 결정적인 차이가 있다. 제시한 최소 KV 비용은 토큰당 4,608 B이므로 16,384개에 75.50 MB다. 80 MB에서는 상태에 4.50 MB만 남고 1% 허용 시에도 5.30 MB다. GGA+PW 5.784비트만으로 약 9.10 MB여서 최소 합계 84.60 MB다. 프롬프트와 작업 공간을 빼고도 전량 보존 PK로는 불가능하다. E-0118 인덱스에 있는 SnapKV-D 대체 경로를 쓰면 실제 비교 방법이 달라진다. 계획 처리량으로 본 8개 본 실험과 5개 사전 실험은 약 20.1~25.6 GPU-h다. 독립 단위는 360문항이며 세 시드 평균의 문항별 짝차이 분산은 패킷에 없다. 제시한 SE 1.3~1.8pp라면 단일 95% 반폭부터 2.55~3.53pp다. 이 수치는 예측치이며 정밀도 때문에 기각하는 것은 아니다."
  contribution: "장문 하이브리드 추론에서 상태의 고정밀 예외 헤드를 확률 반올림으로 대체해 KV에 더 많은 메모리를 돌릴 수 있는지 결정한다. 유효한 패배라면 비교한 상한과 헤드 배분에서 해당 대체 방법을 폐기할 수 있다."
  repair: "공개 LoReS의 값 축 그룹화와 반올림을 기준으로 구현을 대조하고, 80 MB에서 필요한 제거 또는 추가 압축을 모든 방법의 비용과 경로에 명시하라. 각 상한에서 실제로 가능한 최선의 기존안, GGA+PW, LoReS, 같은 폭의 RTN 쌍을 모두 상대로 승리해야 SR을 채택하도록 판정을 하나로 정하라. 균일 폭 실험의 조기 폐기를 없애고, SR8을 독립적으로 채택하거나 폐기하려면 SR16을 유지한 채 SR8 허용 여부만 달리한 최적 배분끼리 비교하라. 전체 방법의 패배로 16비트 미만 SR 전체를 폐기하지 마라."
  accept_if: ""
  design: ""
```

```searches
searches:
- query: "LoReS stochastic rounding INT8 GDN FP16 per head mixed precision joint KV budget github 2026"
  where: "GitHub 공식 저장소 및 arXiv 부록 G.1"
  hits: ["github:camail-official/LoReS", "arXiv:2611.01864 Quantizing Recurrent Language Models Is Easier Than You Think"]
  open: "공개 구현과 INT8 반올림 직접 비교는 확인했다. 4B에서 KV와 상태를 공동 배분하는 상한별 비교는 남아 있다."
- query: "KV cache stopping time counterfactual compression threshold reasoning progressive KV quantization split recurrent state arrival policy"
  where: "웹 및 arXiv"
  hits: ["arXiv:2505.18610v2 PM-KVQ", "arXiv:2610.39931 Low-Bit GDN Recurrent-State Quantization"]
  open: "배분별 도달 확률을 공유하거나 따로 예측했을 때의 선택 가치 비교는 확인하지 못했다."
refs:
- id: "github:camail-official/LoReS"
  title: "Code for the paper \"Quantizing recurrent language models is easier than you think\""
  url: "https://github.com/camail-official/LoReS"
  checked: "2026-12-14"
papers: []
```