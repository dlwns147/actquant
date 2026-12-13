두 후보 모두 **REJECT**입니다. 선행 연구가 이미 답한 질문은 없지만, 현재 승리 조건으로는 각 후보가 내리려는 결정을 정당화할 수 없습니다.

- **K1 · moderate** — 중간값의 일부 정보만 전달해도 실제 후속 계산에 성공한 것처럼 판정될 수 있습니다.
- **K2 · strong** — 고정 예산에서 토큰 수와 정밀도의 교환관계는 중요한 질문입니다. 그러나 비교군 사이에서 상태 정밀도까지 달라지고, 가장 가까운 선행 방법이 선택 비교군으로 빠져 있습니다.

### K1 — 상태가 중간값을 실제로 공급하는가

[How Linear Attention Remembers §4.1 및 부록 E](https://arxiv.org/html/2609.33093v1)는 Qwen3.5-4B에서 순환 상태 이식의 기여가 작다는 근거를 제공합니다. [Who Asks, Who Answers §4.2](https://arxiv.org/html/2611.01909v1)는 순환층의 표현을 이식하면 조회 대상 자체가 바뀔 수 있음을 보여줍니다. 중립 KV를 사용하는 이번 개입은 이러한 조회 경로 설명을 상당 부분 차단합니다.

남은 문제는 **두 정답만 정규화한 확률이 실제 계산 성공을 보장하지 않는다**는 것입니다.

예컨대 A와 B의 중간값이 홀짝에서 다르고 후속 연산이 홀짝을 보존한다면, FP32 상태가 홀짝 정보만 전달해도 두 결과의 상대 확률을 바꿀 수 있습니다. 실제 정답 두 개에 배정된 확률의 합이 0.001에 불과해도 FP32에서 \(q_A=0.4,\ q_B=0.6\), GGA+PW에서 둘 다 0.5이면 주 추정량은 +10%p입니다. 온전한 KV 대조군은 정상적으로 계산하고 무관 이식군은 효과가 없어도 이 반례가 성립합니다.

[2606.29522의 계산 상태 검증 및 부록 B](https://arxiv.org/html/2606.29522v2)는 편집된 상태에 후속 연산을 적용한 결과의 일치 여부를 직접 평가합니다. K1도 같은 출처에 서로 다른 후속 연산을 적용하고, 전체 출력에서 새로운 계산 결과가 실제로 선택되는지를 판정해야 합니다.

비용 자체는 현재의 기각 근거가 아닙니다. 제시된 처리량을 가정하면 개발 64쌍과 평가 1,600쌍의 이력 재생은 약 31.6 GPU-h입니다. 독립 쌍 기준 최악의 정규근사 반폭은 4.9%p입니다. 다만 수정된 결과 지표의 분산과 처리량은 아직 측정되지 않았습니다.

### K2 — 같은 예산에서 토큰 수를 줄이는 편이 유리한가

[꼭 비교해야 할 BreadthKV §3 및 §5.1](https://arxiv.org/html/2610.05685v1)는 저비트 양자화와 퇴출을 결합합니다. 60문항으로 비트 폭을 선택하며, 순수 퇴출 방법 다섯 개 중 최선보다 18개 조건 중 17개에서 우수했습니다. PK가 이 방법을 대표한다는 근거는 없습니다.

또한 [GateSight 표 3](https://arxiv.org/html/2610.14754v2)의 온라인 생성 결과는 Qwen3.8-27B AIME에서 평균 90.6%, 전체 KV에서 95.0%입니다. 후보가 인용한 98.8%는 이 생성 실험의 수치와 구분해야 합니다.

현재 비교에서는 다음 결과가 가능합니다.

| 구성 | 가상 정답률 |
|---|---:|
| PK + FP32 상태 | 73.6% |
| R-KV + KV4 + GGA+PW | 77.6% |
| 저비트 전체 보존 + GGA+PW | 80.6% |
| BreadthKV + GGA+PW | 82.0% |

모든 길이 구간에서 같은 차이가 나고 신뢰구간이 충분히 좁다고 가정하면 후보의 WIN이 성립합니다. 그러나 실제 선택은 저비트로 더 많은 토큰을 보존하는 구성입니다. 반대로 R-KV가 패배해도 GateSight를 비롯한 다른 퇴출 방법까지 폐기할 근거는 없습니다.

구현 측면에서도 [R-KV 공개 vLLM 문서](https://github.com/Zefan-Cai/R-KV/blob/main/vLLM/README.md)는 물리 블록 반환 옵션이 기본적으로 꺼져 있으며, 활성화할 때의 보존 한도에 버퍼가 포함됨을 명시합니다. 메모리 계산에 이 조건을 반영해야 합니다.

정밀도는 문항 1,086개를 독립 단위로 계산해야 합니다. 불일치율 25%라는 후보 가정 아래 세 시드의 문항 내 상관이 0이면 약 ±1.72%p, 1이면 약 ±2.97%p입니다. 실제 문항별 대응 결과는 **missing in packet**입니다. 16,384토큰을 전부 생성하는 경우에도 두 신규 군은 3,000 tok/s 가정에서 약 9.9 GPU-h입니다. 비용보다 비교의 식별 문제가 먼저입니다.

```gate
gate:
- id: "K1"
  verdict: REJECT
  class: moderate
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-13 재사용: searches.jsonl 1059 'LLM hybrid linear attention generated scratchpad counterfactual swap recurrent state same query identify answer identity reasoning KV cache content', 1060 'arxiv causal state swap chain of thought counterfactual intermediate values patches hidden state reasoning scratchpad activation patching arithmetic token operands'. 2026-12-13 추가: Qwen3.5 hybrid interchange causal mediation scratchpad operand donor state late operation, recurrent state hybrid scratchpad donor swap generated intermediate reasoning counterfactual Gated DeltaNet. HISTORY, experiments/index, claims, graveyard, outcomes, literature에서 transplant, patching, 이식, 중간값, GDN retrieval, eviction 검색."
  nearest: "arXiv:2609.33093 §4.1 Fig.6 및 Appendix E, arXiv:2611.01909 §4.2 Fig.3b, arXiv:2606.29522 §3 및 Appendix B. 내부 E-0047 hold / C-0145 parked / G-0164, E-0100 audited hold, E-0111 audited kill."
  shown: "2609.33093의 Qwen3.5-4B 검색·갱신·통합에서 순환 및 로컬 상태가 전체 출처 이식 효과의 0.2–3.6%, KV가 96–100%를 회복했다. 2611.01909의 Address 이식은 조회 대상을 97–99% 바꿨다. 2606.29522는 학습된 상태 추적 모델에서 후속 상태 일치율 0.80/0.91을 직접 확인했다. E-0047은 FP 문서 처리 뒤 상태를 양자화했을 때 오조회가 6/200에 그쳐 해당 원인설을 보류했다. G-0164의 초과 오조회 10% 부활 조건은 충족되지 않았다. 이번 질문은 반복 기록과 생성 중간값을 다루므로 그 부모의 재시험은 아니다. E-0100은 32K MATH 400문항에서 상태 압축의 종료 손실을 확인했지만 중간값 전달을 측정하지 않았다."
  open: "8K 생성 이력에서 출처 KV와 convolution cache를 차단했을 때 FP32 GDN이 GGA+PW보다 출처 중간값에 대한 새로운 연산의 실제 성공률을 5%p 이상 높이는가."
  reason: "중립 KV는 다른 기록을 조회하는 설명을 차단하지만 부분 정보에 따른 상대 로짓 이동은 남는다. 홀짝만 유지하고 홀짝 보존 연산을 받는 경우처럼 실제 계산 없이도 출처별 결과 후보의 선호가 달라진다. 두 결과의 전체 확률 합이 0.001이어도 FP32 q[S_A]=0.4, q[S_B]=0.6, 저비트는 각각 0.5이면 d 차이 +10%p다. 온전한 대조와 무관 대조도 통과할 수 있다. 따라서 현 WIN은 중간값을 이용한 계산과 양립하지 않는 결과도 허용한다. 개발 포함 최대 이력 재생 31.6 GPU-h는 600 tok/s 가정의 투영치이며 1600쌍의 최악 정규근사 반폭 4.9%p는 기존 지표에만 해당한다. 비용 기각은 아니다."
  contribution: "활성 상태 정밀도가 사라진 생성 중간값을 새로운 계산에 사용할 능력을 바꾼다는 증거는 KV를 줄여 상태를 보호하는 정책을 시험할 근거가 되고, 유효한 음성 결과는 해당 이력과 코덱에서 그 근거를 폐기한다. 실제 예산 배분은 별도 비교가 필요하다."
  repair: "동일 출처에 서로 다른 후속 연산을 교차 적용하고 부분 속성만으로 결과를 고를 수 없도록 반사실 결과를 구성하라. 전체 출력에서 출처별 새 계산 결과의 실제 일치율을 주 판정으로 삼고 두 후보 정규화 확률은 보조 지표로 남겨라. 수정된 지표에 대해 개발 쌍으로 계산 가능성, 대응 분산과 전 군 비용을 확인하라."
  accept_if: ""
- id: "K2"
  verdict: REJECT
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-13 재사용: searches.jsonl 1054 'arxiv R-KV 2505.24133 LazyEviction 2506.15969 Random Attention 2609.03430 long reasoning cache eviction KV output accuracy', 1066 'R-KV redundancy-aware KV eviction reasoning hybrid Qwen3.5 Gated DeltaNet decode eviction long chain-of-thought', 1067 'KV cache eviction hybrid linear attention model recurrent state compensates evicted tokens reasoning decode 2026', 1068 'arXiv 2610.14754 abstract (GateSight)'. 2026-12-13 추가: BreadthKV github decode code spend bytes quantization 2610.05685, R-KV Cai github rkv compression repo redundancy-aware KV cache reasoning, hybrid decode KV cache tradeoff eviction quantization Qwen3.5 after:2026-12-12. HISTORY, experiments/index, claims, graveyard, outcomes, literature에서 eviction, 퇴출, BreadthKV, R-KV, PK, 144.83, inherited KV, E-0097, E-0111 검색."
  nearest: "arXiv:2610.05685 §3 및 §5.1 Table 2, arXiv:2610.14754v2 Table 3, arXiv:2505.24133v4 §3.4 및 §4 Fig.4, Zefan-Cai/R-KV vLLM/README.md FREE_BLOCKS 및 BUFFER. 내부 E-0111 closed kill audit pass, O-new-1~3, E-0097 audited kill / G-0171, E-0079 done / G-0170, E-0100 audited hold."
  shown: "BreadthKV는 헤드별 동일 KV 바이트에서 128토큰 FP16 창과 양자화된 과거 KV 및 퇴출을 결합하고 60문항으로 폭을 선택한다. 세 dense 모델의 18개 조건 중 17개에서 최선의 순수 퇴출을 이겼다. GateSight의 Qwen3.8-27B 32K AIME 온라인 결과는 4K/3K/2K 보존에서 93.3/91.7/86.7%, 전체 KV 95%다. E-0111은 144.83 MB에서 후기 상태 전환과 PK를 비교해 전환을 폐기했다. O-new-1~2는 등록된 다섯 정책의 교차검증 선택 이득을 제한한다. E-0097은 32K에서 점수 변경을 폐기했고 G-0171은 종료 예측 점수나 차이가 나는 예산을 부활 조건으로 둔다. E-0079는 고정 이력에서 KV2 읽기 손실을 확인했다. 어느 기록도 동일 상태에서 생성 KV 보존량과 정밀도를 비교하지 않았다."
  open: "Qwen3.5-4B W4의 144.83 MB, 16K 생성에서 상태 코덱과 나머지 비용을 맞추고 실제로 가능한 최선의 저비트 다수 보존 및 혼합 방식과 비교할 때 고정밀 소수 보존이 3%p 이상 우수한가."
  reason: "PK는 FP32 상태이고 두 퇴출군은 GGA+PW다. R-KV+KV4 자체도 양자화와 퇴출을 결합한다. PK 73.6%, R-KV+KV4+GGA+PW 77.6%, 동일 상태 저비트 전체 보존 80.6%, BreadthKV+GGA+PW 82.0%라면 모든 구간에서 WIN이 가능해도 실제 선택은 다수 보존이다. 역으로 R-KV만 패배해도 GateSight까지 폐기할 수 없다. 비교 대상이 빠진 설계상 문제다. 1086문항 내 세 시드 불일치 25% 가정에서 상관 0~1의 대응 반폭은 약 1.72~2.97%p이고 실제 대응 행은 missing in packet이다. 3000 tok/s 가정에서 두 신규 군의 최대 생성량은 약 9.9 GPU-h다. 공개 vLLM 구현은 블록 반환이 기본 비활성이고 활성 시 budget+buffer를 요구한다. 이 비용을 반영한 실제 용량은 미확인이다."
  contribution: "하이브리드 장출력에서 동일 메모리로 더 많은 저비트 KV를 유지할지 고정밀 KV를 선별할지 결정하며, 유효한 패배는 해당 예산과 모델에서 검증한 고정밀 퇴출 전략에 대한 추가 투자를 중단시킨다."
  repair: "동일 상태 코덱에서 저비트 전체 보존, BreadthKV 방식의 보정된 혼합 보존, 고정밀 퇴출을 실제 허용 바이트에 맞춰 비교하라. PK를 전체 정책 기준으로 유지하고 하이브리드용 GateSight 등 적격 최강 퇴출법을 포함하거나 제외 근거를 제시하라. 상태 선택까지 포함한 정책 간 우열과 동일 상태에서의 수량·정밀도 효과를 분리하고 실패 결론을 시험한 방법 범위로 제한하라. 프롬프트, 잔여 창, 버퍼, 점수 작업 공간까지 포함해 용량을 다시 계산하고 문항 단위 대응 추론을 적용하라."
  accept_if: ""
```

```searches
searches:
- date: "2026-12-13"
  query: "Qwen3.5 hybrid interchange causal mediation scratchpad operand donor state late operation; recurrent state hybrid scratchpad donor swap generated intermediate reasoning counterfactual Gated DeltaNet"
  where: "Web, arXiv §4.1 및 Appendix E of 2609.33093, §4.2 of 2611.01909, §3 및 Appendix B of 2606.29522"
  found: ["arXiv:2609.33093", "arXiv:2611.01909", "arXiv:2606.29522"]
  conclusion: "기존 문헌은 회상 경로와 후속 상태 계산 검증을 각각 다룬다. 생성 이력에서 활성 상태 코덱별 후속 계산 성공률을 비교한 추가 논문은 확인하지 못했다."
- date: "2026-12-13"
  query: "BreadthKV github decode code spend bytes quantization 2610.05685; R-KV Cai github rkv compression repo redundancy-aware KV cache reasoning; hybrid decode KV cache tradeoff eviction quantization Qwen3.5"
  where: "Web, arXiv method sections and official R-KV vLLM release"
  found: ["arXiv:2610.05685", "arXiv:2610.14754v2", "arXiv:2505.24133", "github:Zefan-Cai/R-KV/vLLM"]
  conclusion: "BreadthKV는 양자화와 퇴출을 결합한다. GateSight의 온라인 AIME 결과와 10% 보존 의미 정확도는 별개다. R-KV 공개 구현은 물리적 블록 반환을 별도로 활성화해야 한다."
refs:
- id: "github:Zefan-Cai/R-KV/vLLM"
  title: "R-KV decoding-time KV-cache compression for vLLM v1"
  url: "https://github.com/Zefan-Cai/R-KV/blob/main/vLLM/README.md"
  verified: true
  checked_at: "2026-12-13"
papers: []
```