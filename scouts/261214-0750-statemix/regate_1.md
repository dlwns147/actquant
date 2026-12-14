두 후보 모두 **질문의 가치는 strong으로 유지하고, 실험 설계는 REJECT**합니다. 1차 반례는 상당 부분 해결됐지만, 여전히 더 나은 방법을 두고 다른 방법을 채택할 수 있습니다. 두 후보 모두 설계 수정 경로로 넘길 수 있습니다.

## K1 — 배분별 압축 도달 확률 예측

**이전 지적은 해결됐습니다.**

이전 지적은 “두 배분의 도달 확률이 같아도 WIN이 가능하다”였습니다. 수정안은 “The two structured searches share the first and third estimates exactly”와 “Every score comes from executing the chosen path at its assigned cap”으로 답했습니다.

이제 도달 후 압축 손실이 서로 달라도 두 검색기가 같은 경로를 선택하면 정답률 차이는 정확히 0입니다. 우회 실험을 보조 지표로 옮긴 것도 적절합니다.

**새로 확인한 선행연구.** [MetaKV §2.3](https://arxiv.org/html/2609.07966v1)은 프롬프트별로 메모리와 지연시간을 예측해 후보를 걸러낸 뒤 정답 확률을 직접 예측합니다. 최선의 고정 구성보다 제약을 만족한 정답 비율을 평균 7pp 높였습니다. [공개 코드](https://github.com/MichaelWang0505/MetaKV)에도 고정 구성과 선택 상한 비교가 있습니다. 이 결과는 직접 예측기를 강한 경쟁 방법으로 뒷받침하지만, 하이브리드의 다음 압축 도달 확률을 따로 예측할 가치는 결정하지 않습니다.

[ReCo](https://arxiv.org/html/2608.04771v1)는 압축에 따른 출력 증가를 확인했지만 완성된 방법에는 조기 종료가 포함됩니다. [ReasonAlloc §5.3](https://arxiv.org/html/2606.11164v1)은 생성 중 헤드별 KV 예산을 재배분합니다. 두 방법 모두 수정안의 핵심 비교를 해결하지 않았습니다.

**결정적 반론 — created by this revision.** 수정안은 “PK, the best eligible static joint cell and qualified published recipes remain deployment comparators”라고 했습니다. 여기에는 공통 분기점 이후 **항상 S30을 선택하는 방법**과 **항상 S20을 선택하는 방법**이 명시돼 있지 않습니다. 처음부터 고정한 KV×상태 구성과 공통 PK 접두부 이후 고정 전환하는 경로는 서로 다른 방법입니다.

다음은 가능한 실제 정답률입니다.

| 방법 | 정답률 |
|---|---:|
| PK | 60% |
| 최선의 기존 정적 구성 | 61% |
| 도달 확률 공유 검색 | 62% |
| 직접 예측 검색 | 62% |
| 배분별 도달 확률 검색 | 69% |
| 공통 분기점에서 항상 S30 선택 | **70%** |

짝차이의 동시 신뢰하한이 충분히 높다고 가정하면 수정안의 WIN이 성립합니다. 그런데 도달 확률을 전혀 예측하지 않는 고정 전환이 더 정확하고 예측 비용도 없습니다. 이 경우 채택해야 하는 방법이 바뀝니다.

이 반론 하나만으로도 현재 채택 규칙을 통과시킬 수 없습니다. 기존 경로를 재사용해 비교할 수 있으므로 질문 자체는 유지할 가치가 있습니다.

**비용과 정밀도 — still open.** 1,200문항, 두 상한, 25% 부대비용 기준으로 64 GPU-h 안에 들어가려면 완전한 경로가 다섯 개일 때 약 1,067 tok/s, 일곱 개일 때 약 1,493 tok/s가 필요합니다. 개발·보정 비용을 별도로 계산한 수치입니다. 수정안의 1,000 tok/s 가정에서는 각각 68.3, 95.6 GPU-h입니다.

12개 동시 비교에서 불일치율이 10%와 20%일 때 예상 반폭은 각각 약 2.6pp와 3.7pp입니다. 새 경로에 대한 문항별 분산, 미사용 문항 수, 패킹 처리량은 아직 확인되지 않았습니다. 이 자료만으로 정밀도 부족을 확정할 수는 없습니다.

## K2 — 헤드별 SR16·SR8 선택

**이전 지적 중 세 가지는 해결됐습니다.**

- “RTN과 동률이어도 SR 커널을 채택한다”에 대해 수정안은 “M1 − M1-RTN is a WIN”을 요구합니다.
- “균일 ALL8·ALL16의 실패로 혼합 SR까지 폐기”하던 사전 중단을 삭제했습니다.
- 80 MB에서 전량 보존이 불가능하다는 지적에 대해 “labelled ‘eviction-assisted’, and excluded from adoption decisions”로 적용 범위를 제한했습니다.

또한 [LoReS 부록 G.1 표 20](https://arxiv.org/html/2611.01864v1)과 [공개 구현](https://github.com/camail-official/LoReS)을 반영했습니다. 9B의 INT8 직접 비교 결과는 혼합 헤드 배분의 효과까지 결정하지 않습니다.

**결정적 반론 — still open.** 이전 지적은 “WIN이 최선의 방법을 고르지 못한다”였습니다. 수정안의 “M1 ships over M0 only if …”와 “M2 ships over M1 only if …”는 인접한 방법 사이의 조건만 규정합니다. 모든 후보를 놓고 채택할 방법을 결정하는 규칙은 여전히 불완전합니다.

| 방법 | 가능한 정답률 |
|---|---:|
| M0 | 60% |
| M1 | 66% |
| M1-RTN | 60% |
| M2 | 72% |
| M2-RTN | **78%** |
| LoReS | 55% |

각 6pp 차이가 충분히 정밀하게 확인됐다고 가정합니다. M1은 채택 조건을 충족하고 M2는 자기 RTN 쌍에 패배합니다. LoReS도 탈락합니다. 그런데 가장 좋은 M2-RTN을 채택하는 규칙이 없습니다. 고정밀 헤드 배치를 바꾼 RTN 방법이 SR 커널보다 12pp 앞서는데도 SR16을 채택할 수 있습니다.

다른 문제가 모두 해결되더라도 이 반론이 남으면 통과할 수 없습니다.

**추가 반론 — created by this revision.**

1. **승리와 보류가 동시에 가능합니다.** “point difference ≥ +3 and the paired 95% lower bound > 0”과 “an interval spanning +3 changes no menu”가 충돌합니다. 예컨대 +4pp에 신뢰구간 [+1,+7]pp이면 WIN과 보류가 동시에 성립합니다. 커널 개발 여부가 달라집니다.
2. **SR8의 폐기 범위가 너무 넓습니다.** “sub-16-bit SR is retired for GDN hybrids”는 특정 M2의 패배에서 도출할 수 없습니다. 특히 공개 LoReS INT8이 이기는 경우와도 양립하지 않습니다. 폐기할 수 있는 범위는 이번 비용 모형과 배분 규칙으로 만든 혼합 SR8 방법입니다.
3. **보정과 후보 선택이 D-005에 어긋납니다.** “64 MATH-train calibration prompts”와 “p2 rows are reused only to select plans”는 벤치마크를 보정과 선택에 쓰는 절차입니다. 비벤치마크 보정 자료에서 선택을 고정해야 합니다. 그렇지 않으면 M0와 SR 방법의 상대 순위가 벤치마크에 맞춘 선택의 영향을 받습니다.

**비용과 정밀도 — still open.** 96 MB도 모든 방법에서 전량 보존을 보장하지는 않습니다. S30의 상태가 약 30 MB라면 최소 KV와 합쳐 약 105.5 MB입니다. S20도 약 95.5 MB여서 프롬프트와 추가 버퍼의 여유가 작습니다. 수정안이 제거 경로를 허용했으므로 이 문제만으로 기각하지 않습니다. 다만 96 MB를 전량 보존 조건으로 해석해서는 안 됩니다.

360문항의 예상 SE 1.3~1.8pp는 단일 비교에서 95% 반폭 2.55~3.53pp입니다. 120문항 첫 구간에서 실제 분산을 확인하는 것은 유용하지만, 같은 자료에서 조기 판정과 최종 판정을 모두 내리려면 그 절차를 반영한 신뢰구간이 필요합니다. 32~38 GPU-h는 제시한 평균 생성 길이에 따른 계획값입니다.

```gate
gate:
- id: K1
  verdict: REJECT
  class: strong
  pattern: strawman-rival
  parent: ""
  missing: ""
  searched: "2026-12-14 기존 검색 재사용 — progressive KV quantization, fixed byte budget, long CoT, non-termination 및 KV cache stopping time counterfactual compression threshold. 수정분 추가 검색 — MetaKV split-specific stopping prediction survival compression arrival loss KV recurrent state policy selection decoding 2026. MetaKV §2.3과 공식 저장소, ReCo 방법 및 ReasonAlloc §5.3 확인."
  nearest: "arXiv:2609.07966 §2.3 및 github:MichaelWang0505/MetaKV, arXiv:2608.04771 §2·방법, arXiv:2606.11164 §5.3. 기존 arXiv:2610.39931 표 10, arXiv:2505.18610v2 §3.1. E-0111 감사 kill 통과, E-0118 미확정."
  shown: "MetaKV는 제약을 만족한 정답 비율이 최선의 고정 구성보다 평균 7pp, 최대 13.5pp 높았다. ReCo는 압축에 따른 출력 증가를 확인했다. ReasonAlloc은 생성 중 헤드별 KV 예산을 재배분한다. E-0111의 기존 다섯 방법 선택 결과는 PK 대비 −0.2pp였다. 이들 결과는 새 공통 접두부 이후의 S20/S30 선택을 결정하지 않는다."
  open: "배분별 도달 확률 검색이 압축 민감도를 따로 예측하는 공유 검색, 직접 정답 예측, 동일 분기점의 최선 고정 전환보다 상한 내 정답률을 높이는가?"
  reason: "이전 지적 '두 배분의 도달 확률이 같아도 WIN이 가능하다'는 'Every score comes from executing the chosen path'로 해결됐다. [created by this revision, 단독 차단] 'PK, the best eligible static joint cell and qualified published recipes'에는 공통 PK 접두부 이후 항상 S20 또는 항상 S30을 쓰는 고정 전환이 명시되지 않았다. PK 60%, 정적 61%, 공유 및 직접 예측 62%, 배분별 검색 69%, 항상 S30 70%이면 현재 WIN이 성립하면서 고정 전환이 더 정확하고 저렴할 수 있다. 검색기 채택 결정이 뒤집힌다. [still open] 1,200문항과 12개 동시 비교에서 예상 반폭은 불일치율 10/20%일 때 2.6/3.7pp다. 1,000 tok/s에 다섯·일곱 경로는 68.3/95.6 GPU-h로 64를 넘는다. 각각 약 1,067/1,493 tok/s 이상 또는 정확한 실행 재사용이 필요하다. 실제 분산·재사용·문항 재고·패킹 속도는 미확인이다."
  contribution: "초기 배분이 다음 압축에 도달할 확률을 따로 예측해야 최선의 고정 전환과 직접 예측보다 정확한 선택을 할 수 있는지 결정한다. 유효한 패배는 해당 경로와 상한에서 별도 도달 예측기의 개발을 중단할 근거가 된다."
  repair: "같은 공통 접두부 이후 항상 S20과 항상 S30을 선택하는 정책을 기존 경로에서 산출해 각 상한의 필수 비교에 포함하라. 이들 및 공유 검색·직접 예측·자격을 충족한 기존 방법을 모두 이겨야 도달 예측기를 채택하라. 선택 상한과 실제 경로 중복을 확인하고 64 GPU-h에서 가능한 정밀도를 측정하라."
  accept_if: ""
  design: "decision: 공동 배분 검색에 배분별 압축 도달 확률 예측기를 넣을지 결정한다. rival: 배분별 압축 민감도만 쓰는 공유 검색, 직접 정답 예측과 공통 접두부 이후 최선의 고정 전환. estimand: 각 상한에서 고정한 배분별 검색이 각 경쟁 방법보다 얻는 문항별 짝지은 최종 정답률 차이. contrast: 128/144.83 MB의 동일한 PK·S20·S30 가능 경로에서 공유 검색, 배분별 검색, 직접 예측, 항상 S20, 항상 S30 및 자격을 충족한 기존 방법을 비교한다. 16,384토큰, 동일 패킹 메모리와 처리량, 실험당 64 GPU-h를 적용한다."
- id: K2
  verdict: REJECT
  class: strong
  pattern: strawman-rival
  parent: ""
  missing: ""
  searched: "2026-12-13~14 기존 Lost in Rounding 및 LoReS 공식 구현·표 20 검색 재사용. 2026-12-14 추가 검색 — Gated DeltaNet stochastic rounding per-head FP16 INT8 mixed precision quantization KV eviction SnapKV 96 MB Qwen3.5."
  nearest: "arXiv:2611.01864 부록 G.1 표 19·20 및 github:camail-official/LoReS, arXiv:2611.12127 표 3, arXiv:2610.39931 표 10. 내부 C-0151/E-0064 HOLD, C-0153/E-0067·C-0155/E-0072·C-0157/E-0074 parked, E-0118 미확정."
  shown: "LoReS는 9B의 동일 INT8 값 축에서 AIME RTN 54.0% 대 SR 79.5%를 보였다. E-0072의 균일 6비트는 실패했으나 혼합 GGA+PW는 80%였다. 혼합 배분과 공동 KV 비용에서 SR16 및 SR8을 추가할 가치는 아직 결정되지 않았다."
  open: "96/128 MB에서 SR16과 SR8을 추가한 혼합 배분이 같은 폭의 RTN 배분과 공개 LoReS 및 최선의 기존 상태 배분을 이기는가?"
  reason: "이전 'RTN과 동률이어도 SR 커널을 채택한다'는 자기 RTN 쌍에 대한 WIN 조건으로 해결됐다. 균일 폭 사전 중단을 삭제했고 80 MB를 제거 허용 보조 결과로 제한했다. [still open, 단독 차단] 이전 'WIN이 최선의 방법을 고르지 못한다'는 여전히 성립한다. M0/M1/M1-RTN/M2/M2-RTN/LoReS가 60/66/60/72/78/55%이고 차이가 정밀하면 M1은 채택 조건을 만족하고 M2는 탈락하지만 최선인 M2-RTN 78%를 채택할 규칙이 없다. [created by this revision] 'point difference ≥ +3 and the paired 95% lower bound > 0'과 'an interval spanning +3 changes no menu'는 +4pp [+1,+7]에서 채택과 보류를 동시에 명령한다. 'sub-16-bit SR is retired for GDN hybrids'는 혼합 M2 패배에서 도출되지 않는다. '64 MATH-train calibration prompts'와 'p2 rows are reused only to select plans'는 D-005와 충돌해 비교 방법 선택을 바꿀 수 있다. [still open] 96 MB의 S30은 최소 105.5 MB여서 제거가 필요하다. 360문항의 예상 단일 반폭 2.55~3.53pp와 32~38 GPU-h는 실측치가 아니다."
  contribution: "장문 하이브리드에서 헤드별 반올림을 독립적인 배분 선택지로 추가할 가치가 있는지 결정한다. 유효한 패배는 해당 상한과 배분 방식의 혼합 SR 선택지를 폐기하고 최선의 기존 또는 RTN 방법을 유지하게 한다."
  repair: "모든 RTN 쌍을 독립적으로 채택 가능한 방법으로 두고 기존 배분과 공개 LoReS를 포함한 전체 후보에서 모순 없는 단일 선택 규칙을 적용하라. 실용적 동률과 불확실성을 분리하고 추가 SR 선택지는 최선의 대안과 해당 선택지를 뺀 배분을 모두 이길 때만 채택하라. 패배의 범위는 시험한 혼합 배분으로 제한하라. 비벤치마크 자료에서 배분을 고정하고 상한별 제거 비용과 단계별 판정의 불확실성을 반영하라."
  accept_if: ""
  design: "decision: 공동 KV·상태 검색에 SR16 및 SR8 헤드 선택지를 추가하고 전용 커널을 개발할지 결정한다. rival: 같은 폭의 RTN 배분만으로 충분하거나 공개 LoReS 및 기존 고정밀 배분이 더 우수하다. estimand: 각 상한에서 선택 가능한 모든 방법 사이의 세 시드 평균 문항별 짝지은 최종 정답률 차이와 SR 선택지 추가의 한계 이득. contrast: 96/128 MB에서 M0, M1, M1-RTN, M2, M2-RTN, 공개 LoReS를 동일한 KV 제거 규칙과 실제 비용으로 비교한다. 360문항×3시드, 16,384토큰, 64 GPU-h 내에서 모든 방법을 채택 가능한 후보로 판정한다."
```

```searches
searches:
- query: "MetaKV split-specific stopping prediction survival compression arrival loss KV recurrent state policy selection decoding 2026"
  where: "arXiv 원문 및 공식 GitHub"
  hits: ["arXiv:2609.07966 MetaKV", "arXiv:2608.04771 ReCo", "arXiv:2606.11164 ReasonAlloc"]
  open: "공통 접두부 이후 하이브리드 상태 배분별 압축 도달 확률을 예측하는 검색과 직접 예측 및 고정 전환의 비교."
- query: "Gated DeltaNet stochastic rounding per-head FP16 INT8 mixed precision quantization KV eviction SnapKV 96 MB Qwen3.5"
  where: "웹 및 arXiv"
  hits: ["arXiv:2611.12127 Lost in Rounding", "arXiv:2611.38968 HybridQuant"]
  open: "96/128 MB에서 헤드별 SR16·SR8 선택지를 추가한 공동 배분과 공개 LoReS의 직접 비교."
refs:
- {id: "arXiv:2609.07966", title: "MetaKV: Adaptive KV Cache Compression for Constrained LLM Inference", url: "https://arxiv.org/html/2609.07966v1", checked: "2026-12-14"}
- {id: "github:MichaelWang0505/MetaKV", title: "MetaKV", url: "https://github.com/MichaelWang0505/MetaKV", checked: "2026-12-14"}
- {id: "arXiv:2608.04771", title: "Fewer Tokens, Smaller Cache: Reward-Coordinated Efficient Reasoning", url: "https://arxiv.org/html/2608.04771v1", checked: "2026-12-14"}
- {id: "arXiv:2606.11164", title: "ReasonAlloc: Hierarchical Decoding-Time KV Cache Budget Allocation for Reasoning Models", url: "https://arxiv.org/html/2606.11164v1", checked: "2026-12-14"}
papers:
- id: "arXiv:2609.07966"
  title: "MetaKV: Adaptive KV Cache Compression for Constrained LLM Inference"
  date: "2026-09"
  result: "최선의 고정 구성보다 제약 충족 정답 비율이 평균 약 7pp, 최대 13.5pp 증가했다."
  assumption: "프롬프트와 구성으로 지연시간, 최대 메모리 및 정답 확률을 예측한다."
  endpoint: "프롬프트별 지연시간과 메모리 제약을 모두 만족하면서 정답을 낸 비율."
  open: "생성 중 공동 KV·상태 전환과 배분별 압축 도달 확률의 추가 가치."
  contradicts: ""
- id: "arXiv:2608.04771"
  title: "Fewer Tokens, Smaller Cache: Reward-Coordinated Efficient Reasoning"
  date: "2026-08"
  result: "세 모델과 여섯 벤치마크에서 생성 토큰을 37~65% 줄이고 지연시간을 2.08~2.35배 개선했다. Llama-8B 평균 정답률은 60.2%로 전체 추론의 62.8%보다 낮았다."
  assumption: "과정 보상으로 압축, 반성 토큰 억제와 조기 종료를 함께 제어한다."
  endpoint: "추론 정답률, 생성 길이, 지연시간."
  open: "자연 종료를 유지한 하이브리드에서 압축 도달 예측만 추가하는 효과."
  contradicts: ""
- id: "arXiv:2606.11164"
  title: "ReasonAlloc: Hierarchical Decoding-Time KV Cache Budget Allocation for Reasoning Models"
  date: "2026-06"
  result: "MATH-500의 512토큰 KV 예산에서 82.50%, SnapKV 63.62%, 균일 R-KV 76.48%였다."
  assumption: "층별 예산을 정하고 생성 도중 헤드별 토큰 보존을 갱신한다."
  endpoint: "고정 KV 토큰 예산에서 MATH-500 및 AIME 정답률."
  open: "고정 바이트에서 순환 상태와 KV를 함께 배분하고 다음 압축 도달을 예측하는 방법."
  contradicts: ""
```