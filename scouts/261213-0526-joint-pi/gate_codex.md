**K1은 PARK, K2는 REJECT입니다.** 두 질문 모두 연구 가치는 있습니다. K1은 실제 코덱에서 과거 KV의 인과적 기여를 분리할 수 있지만, 판정 가능한 문항 수가 확인되지 않았습니다. K2는 기존의 앞쪽 층 보호 방법만으로도 제안한 승리 조건을 충족할 수 있습니다.

## K1 — PARK · moderate

**가장 강한 반론은 내부 실험에서 이미 실용적인 효과가 사라졌다는 점입니다.** E-0070은 4B 문서 345개에서 과거 KV 복구로 PG-19와 FreeLaw의 손실이 각각 0.0056, 0.0041 nat 감소했다고 보고했습니다. 그러나 E-0082에서는 실제 GGA 비트폭을 적용하자 24개 층 모두에서 복구 가능한 잔차가 거의 사라졌습니다. KV 노출을 고려한 재배분도 기존 GGA보다 나빴습니다.

다만 이 결과로 K1을 폐기할 수는 없습니다. 기존 실험은 일시적인 교란 뒤의 교사 강제 토큰 손실을 측정했습니다. K1은 반복적으로 압축하면서 생성한 동일 이력에서 이후 정답 종료 확률을 측정합니다. E-0108은 아직 `running`이며, 제안서의 ZebraLogic 격차는 MATH에서 이 개입으로 회복할 수 있는 크기를 알려주지 않습니다.

가장 가까운 외부 결과는 [RidgeFill 표 23](https://arxiv.org/html/2611.09709v1)입니다. Qwen3.5-9B에서 상위 GDN 15개 층의 근사 상태를 유지하고 어텐션 5개 층의 키와 값을 교체해 추가 손실의 91.5%를 제거했습니다. [HybridQuant §7.1](https://arxiv.org/html/2611.38968v1)은 정적 양자화의 상호작용이 작다고 보고했지만, 생성 도중 작성된 KV의 출처를 바꾸는 개입은 다루지 않았습니다.

**현재 2×2 개입은 제시한 경쟁 설명을 구분할 수 있습니다.** 상태 출처를 고정한 두 비교가 모두 개선되면 현재 상태만으로 결과가 결정된다는 설명과 단순한 출처 일치 효과는 모두 탈락합니다. 다만 종료 자체의 개선과 종료한 답의 정확도 개선은 구분해야 합니다. 주된 결론은 정답 종료율에 대한 과거 KV의 기여까지입니다.

### 실행 가능성

제안한 동시 신뢰구간을 적용하면 각 비교의 근사 반폭은 \(2.24\sqrt{(d-\delta^2)/n}\)입니다. \(d\)는 두 분기의 정답 여부가 다른 문항 비율입니다.

| 적격 문항 | 불일치율 가정 | 보수적 반폭 | WIN에 필요한 관측 차이 |
|---:|---:|---:|---:|
| 800 | 25% | 3.96%p | 8.96%p 초과 |
| 800 | 40% | 5.01%p | 10.01%p 초과 |
| 500 | 25% | 5.01%p | 10.01%p 초과 |

실제 효과가 9%p일 때 하한이 5%p를 넘을 수 있는 정밀도를 목표로 하면, 보수적으로 불일치율 25%에서 784개, 40%에서 1,255개가 필요합니다. 이는 검정력 보장이 아닌 신뢰구간 반폭 기준입니다.

등록·재처리·네 분기를 합친 약 7,373만 토큰 위치와 5.85 GPU-h 계산은 맞습니다. 4장으로 4시간을 지키려면 부대 비용을 제외하고도 GPU당 약 1,280 tok/s가 필요합니다. 기존 엔진의 3,500 tok/s는 이 개입의 실측치가 아닙니다.

가장 싼 판정은 별도 개발 문항에서 **가용 시간과 미사용 문항 안에서 달성할 수 있는 두 비교 중 더 나쁜 쪽의 반폭**을 재는 것입니다. 64개가 등록 전 문항이라면 적격률 16%에서 실제 분기 비교는 약 10개뿐이므로, 이 수치만으로 불일치율을 정밀하게 안다고 간주할 수 없습니다.

연구 가치를 moderate로 둔 이유는 배포 선택이 아직 남기 때문입니다. 제안서의 메모리 계산대로라면 처음부터 FP32 상태를 유지해도 동일한 16K 피크에 들어갑니다. 양성 결과는 공동 배분에서 과거 KV의 복구 비용을 고려할 근거가 되고, 음성 결과는 해당 조건에서 복구 경로 하나를 폐기합니다.

## K2 — REJECT · strong

**긴 생성에 맞춘 공동 탐색이 필요한지를 밝히는 질문은 중요합니다. 현재 WIN은 그 필요성을 입증하지 못합니다.**

가장 결정적인 선행 결과는 [When Dynamic Scaling Fails §8, 표 4](https://arxiv.org/html/2610.15139v1)입니다. 0.8B·2B에서 문서를 분리해 검증했을 때, 앞쪽 세 층을 INT8로 보호하고 나머지를 INT2로 두는 평균 4비트 정책이 균일 배분보다 좋았습니다. 저자들은 다음과 같이 보고합니다.

> Rescue selection, a matched-budget knapsack optimizer, and a trivial “protect the first three layers” baseline return numerically identical results

따라서 이 논문은 K2의 Stage A가 성공할 수 있다는 직접적인 근거이기도 합니다. 층별 민감도가 집중되더라도 긴 생성 기반 탐색의 추가 가치는 없을 수 있습니다.

다음은 **가상의 반례**입니다.

| 같은 메모리 상한에서 허용되는 정책 | 긴 출력 정답률 |
|---|---:|
| 최선의 균일·GGA 재배분 셀 | 60% |
| KV3 고정, 앞쪽 두 GDN 그룹만 FP32 | 70% |
| 긴 생성 기반 공동 탐색 | 70% |

앞쪽 두 그룹이 격차의 60% 이상을 회복하고 HELMET 손실이 없다면 제안한 WIN은 성립할 수 있습니다. 이때 배포자는 KV 정밀도를 층별로 탐색할 이유도, 긴 생성으로 배분을 학습할 이유도 없습니다. 더 싼 앞쪽 층 보호법을 선택하면 됩니다.

반대로 Stage A의 단일 그룹 효과가 균일해도 KV 정밀도와 상태 정밀도의 조합에 따라 최선의 배분이 달라질 수 있습니다. 따라서 해당 KILL로 공동 탐색 전체를 폐기할 수도 없습니다.

내부 기록에서도 E-0049는 정확한 바이트 일치 후 GGA의 기존 승리가 뒤집혔고, E-0050은 방향 기반 배분이 GGA에 14%p 졌습니다. G-0165의 부활 조건은 충족되지 않았습니다. E-0109는 GGA 예산 변경을 측정 중이므로 그 결과를 이미 확보한 경쟁 기준처럼 사용할 수 없습니다.

### 필요한 수정

- **직접 비교할 정책**은 앞쪽 층 우선 보호, 동일 탐색공간의 단기 민감도 기반 배분, KV와 상태를 따로 최적화한 배분, 긴 생성 기반 공동 배분입니다. [GGA 표 7–8](https://arxiv.org/html/2610.39931v1)의 실제 PW 비용과 [공개 구현](https://github.com/HallerPatrick/StateQuant/blob/main/docs/methods.md)을 적용하고, 동일 피크에 들어오는 PM-KVQ 및 상태 코덱도 포함해야 합니다.
- **판정 기준**은 동일 비용에서 이 대안들보다 공동 탐색이 실제로 우수한지입니다. 제안한 70% 회복·추가 바이트 40% 조건도 현재 WIN에서 빠져 있습니다.
- **비용과 데이터**도 수정이 필요합니다. Stage A와 B만 합쳐 13,440개 생성입니다. 모두 16K를 소진하면 약 2.20억 토큰, 3,500 tok/s 가정으로 약 17.5 GPU-h입니다. 등록, 대조군, 최종 평가, 긴 입력은 별도입니다. 64 GPU-h 초과가 입증된 것은 아닙니다. 다만 현재 계획은 D-005의 벤치마크 보정 금지와 D-006의 탐색 예산을 반영하지 않았습니다. 최종 평가 문항별 짝지은 결과와 적격 수는 패킷에 없어 ±3%p 동등성도 확인할 수 없습니다.

```gate
gate:
- id: "K1"
  verdict: PARK
  class: moderate
  pattern: ""
  parent: "C-0154 / E-0070 hold, audit pass / E-0082 done, method route closed"
  missing: "미사용 문항과 실행 시간 안에서 두 KV 출처 비교 중 더 큰 동시 95% 반폭을 4%p 이내로 만들 수 있는가. 자기 캐시 재설치 검증 후 개발 문항에서 등록률, 두 짝의 불일치율, 실제 분기 처리량을 함께 측정하고 남은 문항 수로 계산한다. 가능하면 인과 개입을 진행하고 불가능하면 현재 9%p 효과를 겨냥한 판정을 보류한다. 실제 적격 수와 분기별 단위 기록은 missing in packet."
  searched: "2026-12-13 재사용 'live running recurrent state KV cache joint hybrid quantization long reasoning Qwen3.5 replay regeneration checkpoints StateTier', '\"cache\" \"splice\" Qwen3.5-9B Qwen3.8 recurrent state prefill 1.31x arxiv values hybrid'. 2026-12-08 재사용 'hybrid linear attention quantization recurrent state error persists in downstream KV cache prefill decode cache patch Qwen3.5 state KV error propagation cross memory retrieval precision weight quantization'. 2026-12-13 추가 'Qwen3.5 cache transplant recurrent state KV recomputation reasoning prefix repair after:2026-12-12', 'recurrent state cache patching KV transplant hybrid GDN decoding counterfactual replay quantization prior history before:2026-12-14'."
  nearest: "arXiv:2611.09709 Table 23, Fig.14, arXiv:2611.38968 §7.1, arXiv:2612.10955 Table 4. C-0154 E-0069 done / E-0070 hold audit pass / E-0082 done negative. E-0100 hold audit pass, E-0108 running."
  shown: "RidgeFill은 Qwen3.5-9B의 상위 GDN 근사 상태를 유지하고 KV 교체로 추가 토큰 손실의 91.5%를 제거했다. E-0070의 4B 단발 교란에서는 두 자료 모두 KV 복구가 유효했으나 E-0082의 실제 GGA 폭에서는 복구 가능한 잔차가 거의 없었고 재배분도 실패했다. CrossReplay는 모델 간 접두부 이전과 재구성 위치를 비교했다."
  open: "W4 KV3 동일 생성 이력에서 반복 GGA+PW가 작성한 완성 KV 그룹을 교체하면 두 상태 출처 각각에서 16K 정답 종료율이 5%p 넘게 증가하는가."
  reason: "두 상태에서 같은 방향의 효과를 요구해 현재 상태만의 설명과 단순 출처 일치 설명을 배제한다. 이전 NLL 비교는 이를 결정하지 않는다. 800개에서 불일치율 25%와 40%의 보수적 반폭은 3.96%p와 5.01%p다. 4%p 목표에는 각각 784개와 1255개가 필요하다. 7373만 위치의 5.85 GPU-h는 기존 엔진 속도에 의한 추정이다. 단일 피크에서는 처음부터 FP32도 가능하므로 배포 우위는 미확정이다."
  contribution: "양성이면 하이브리드 상태 정밀도 전환 연구에 과거 KV 복구 비용을 포함하고, FP32 상태에서의 음성이면 해당 모델·코덱·이력에서 일반적인 KV 재작성 경로를 폐기한다."
  repair: "짝지은 정밀도와 적격 문항 수를 실제 분기 비용으로 확인한다. 정답 종료 개선과 미종료 자체의 감소를 분리해 해석한다."
  accept_if: "미사용 문항과 허용 자원에서 두 효과 모두 목표 반폭을 충족하고 실제 GGA+PW 및 캐시 복구 경로가 검증된 경우 재심한다."
- id: "K2"
  verdict: REJECT
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-13 재사용 'December 2026 hybrid Qwen3.5 joint KV cache recurrent state quantization dynamic allocation', 'site:arxiv.org/abs hybrid Qwen state quantization KV allocation after:2026-12-09 before:2026-12-14 recurrent state inference'. 2026-12-09 재사용 'recurrent state quantization allocation decode position dependent sensitivity short-answer vs long generation linear attention heads adjoint'. 2026-12-13 추가 'Qwen3.5 mixed precision layerwise KV GDN state allocation NSGA-II long rollout after:2026-12-12', 'recurrent state KV hybrid mixed bit allocation per-layer quantization long horizon calibration GDN reasoning arxiv before:2026-12-14'."
  nearest: "arXiv:2610.15139 §8 Fig.4 Table 4, arXiv:2610.39931 Tables 7–8 and StateQuant docs/methods.md gga(bits,pw), arXiv:2611.38968 §7.1, arXiv:2505.18610 §§4.2–4.3. C-0146 refuted, E-0049 kill audit pass, E-0050 kill audit pass, G-0165 graveyard, E-0082 done negative, E-0100 hold, E-0108 and E-0109 running."
  shown: "0.8B와 2B의 문서 분리 평가에서 평균 4비트의 앞쪽 세 층 보호가 학습 및 최적화 배분과 동일했다. 4B GGA+PW는 5.784비트에서 69.83%로 STEP+PW 5.790비트의 63.67%를 이겼다. E-0049는 정확한 바이트 일치 후 기존 승리가 뒤집혔고 E-0050의 방향 배분은 GGA에 14%p 졌다. 어느 결과도 제안한 공동 방법을 직접 판정하지 않았다."
  open: "같은 실측 피크와 탐색 비용에서 긴 생성 기반 공동 배분이 앞쪽 층 보호, 단기 민감도 기반 동일 공간 탐색, 독립 축 배분 및 최강 공개 코덱보다 우수한가."
  reason: "KV3 고정과 앞쪽 두 GDN 그룹 FP32 보호만으로 균일 셀 60%에서 70%에 도달하고 공동 탐색도 70%라면 집중도와 8%p WIN을 모두 만족할 수 있다. 이때 기존 방법을 선택한다. 단일 그룹 효과가 균일해도 KV와 상태의 조합 효과는 남을 수 있어 KILL도 과도하다. 13440개 생성은 16K 소진 시 약 17.5 GPU-h로 추정되며 대조군과 최종 평가가 빠져 있다. 비용 초과를 근거로 기각하지 않았다."
  contribution: "공동 탐색이 같은 비용의 독립 배분과 앞쪽 층 보호를 이기면 하이브리드 배포의 보정 및 메모리 배분 방식을 바꾸고, 유효한 동등성 결과면 해당 모델과 예산에서 긴 생성 공동 탐색을 폐기한다."
  repair: "앞쪽 층 우선 보호와 동일 공간의 단기 보정 및 독립 배분을 직접 이겨야 하는 방법 비교로 바꾼다. PM-KVQ와 적격 공개 상태 코덱을 같은 피크에서 평가한다. 단일 그룹 집중도를 공동 탐색의 필수 조건에서 제거하고 70% 회복 및 40% 비용 가설을 실제 판정에 연결한다. D-005와 D-006을 반영한다."
  accept_if: "수정된 WIN으로 기존의 앞쪽 층 보호만으로는 통과할 수 없고, 독립 배분 대비 공동 탐색의 추가 가치를 같은 비용과 판정 가능한 짝지은 정밀도에서 구분할 때 재심한다."
```

```searches
searches:
- date: "2026-12-13"
  query: "recurrent state cache patching KV transplant hybrid GDN decoding counterfactual replay quantization prior history before:2026-12-14"
  where: "web, arXiv abstract and PDF"
  purpose: "동일 이력의 상태 복구와 과거 KV 교체를 구분하는 선행 개입 확인"
  found: ["arXiv:2612.10955", "arXiv:2612.08134", "arXiv:2611.38968"]
  conclusion: "CrossReplay는 모델 간 접두부 이전 시 반복 캐시를 재구성한다. 동일 모델의 저비트 생성 이력에서 KV 출처별 정답 종료 효과는 미결이다."
- date: "2026-12-13"
  query: "recurrent state KV hybrid mixed bit allocation per-layer quantization long horizon calibration GDN reasoning arxiv before:2026-12-14"
  where: "web, arXiv HTML, StateQuant implementation"
  purpose: "층별 공동 배분의 경쟁 방법과 긴 생성 보정의 추가 가치 확인"
  found: ["arXiv:2610.15139", "arXiv:2610.39931", "arXiv:2611.38968"]
  conclusion: "층 민감도 집중은 앞쪽 층 보호만으로도 나타난다. 공동 탐색의 추가 가치는 해당 경쟁 방법을 직접 비교해야 판정할 수 있다."
refs:
- id: "arXiv:2612.10955"
  title: "CrossReplay: Prefix Caching Across Hybrid Language Models"
  url: "https://arxiv.org/pdf/2612.10955"
  verified: true
  checked_at: "2026-12-13"
papers:
- id: "arXiv:2612.10955"
  title: "CrossReplay: Prefix Caching Across Hybrid Language Models"
  date: "2026-12"
  result: "표 4에서 Qwen 계열 모델 간 접두부를 이전할 때 Source Replay와 Target Replay의 우위가 작업과 이전 방향에 따라 달라졌다."
  assumption: "중간 접두부의 반복 상태를 따로 저장하지 않아도 필요한 경계에서 재구성할 수 있다."
  endpoint: "모델 간 접두부 이전 이후 작업별 품질과 재구성 비용"
  open: "동일 모델에서 저비트 반복 상태가 작성한 과거 KV를 교체하면 상태 복원 이후의 긴 생성 정답 종료율이 개선되는가."
  added: "2026-12-13"
```