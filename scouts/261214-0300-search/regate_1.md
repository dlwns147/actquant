수정안에 K1과 K2가 모두 포함되어 있어 두 후보를 각각 재심했습니다.

| 후보 | 가치 | 이전 판정 | 재심 판정 | 핵심 이유 |
|---|---|---|---|---|
| K1 | strong | REJECT | **REJECT** | 새 비교군의 메모리 초과와 잘못된 채택 규칙 |
| K2 | strong | REJECT | **PARK** | 실제 생성 경로의 일치 빈도를 먼저 측정해야 함 |

## K1 — 기존 반론은 해소됐지만 새 판정 규칙에 문제가 있습니다

### 이전 반론에 대한 답변

| 이전 반론 | 수정안의 대응 문구 | 판단 |
|---|---|---|
| “같은 16비트 비용의 주요 경쟁 방법이 최종 비교에서 빠졌다.” | “C-fp16RTN; C-fp16SR; C-bf16SR” | 해소 |
| “정적 KV3+FP32는 초기 KV 정밀도가 더 높은 C의 상한이 아니다.” | “There is no early stop on a static arm.” | 해소 |
| “한 상한의 결과로 모든 상한의 순서를 결정하는 규칙도 D-094에 맞지 않는다.” | “Caps: 144.83 MB … 125 MB, 105 MB.” | 해소 |
| SR의 효과와 배분 방법의 효과를 구별해야 한다. | “They never enter WIN.” | SR 해석은 해소됐으나 다른 원인 해석이 WIN에 추가됨 |

[StateTier 표 1](https://arxiv.org/html/2612.07603v2)은 FP16 실행 상태의 손실이 BF16보다 작다는 점을 뒷받침합니다. 반올림 방식을 명시하지 않았다는 수정안의 설명도 적절합니다. [Lost in Rounding §6](https://arxiv.org/html/2611.12127v1)의 BF16 SR 결과까지 고려하면 세 방법을 최종 비교에 넣은 변경은 타당합니다.

### 1. 새 상한에서 LS가 들어가지 않습니다 — `created by this revision`

수정안은 **“LS (GGA+PW late switch, static KV3)”**를 세 상한 모두에서 필수 비교군으로 지정했습니다.

제시된 바이트 공식을 그대로 적용한 결과입니다. 아래 수치는 입력 토큰, 최근 토큰 창, 변환 작업 공간을 제외한 낙관적인 하한입니다.

| 16,384개 KV 토큰 기준 | 최소 메모리 | 105 MB | 125 MB | 144.83 MB |
|---|---:|---|---|---|
| KV2 + FP32 + conv | 127.01 MB | 초과 | 초과 | 가능 |
| KV3 + GGA+PW + conv | 약 119.3 MB | 초과 | 가능성 있음 | 가능 |
| KV3 + 16비트 + conv | 135.40 MB | 초과 | 초과 | 가능 |
| KV2 + 16비트 + conv | 101.84 MB | 여유 3.16 MB | 가능 | 가능 |

105 MB에서는 KV3만으로도 109.05 MB입니다. 상태를 전혀 저장하지 않아도 정적 KV3를 유지할 수 없습니다.

16비트 방법도 105 MB에서 여유가 작습니다. 최근 127개 토큰이 압축 KV를 대체하는 방식이라면, 16,383번째 토큰에서 필요한 메모리는 약 105.41 MB입니다. 프롬프트와 작업 공간도 추가됩니다. 따라서 이 상한에서 어떤 방법이 실제로 동작하는지 다시 계산해야 합니다.

PK에만 SnapKV-D를 허용하면 비교 대상의 성격도 달라집니다. [Hold Onto That Thought의 방법 설명과 표 6](https://arxiv.org/html/2512.12008v1)은 SnapKV-D 자체가 강한 추론용 퇴거 방법임을 보여줍니다. 14B 모델의 MATH500에서 512토큰 예산으로 45%, 전체 캐시에서 47%였습니다. 퇴거가 개입하는 상한에서는 이를 포함한 배분 방법 전체를 비교해야 합니다.

### 2. 비열등성이 16비트 단계의 필요성을 증명하지 않습니다 — `created by this revision`

수정안의 결정적 문구입니다.

> “If it is, the 16-bit step is the active ingredient.”

다음 결과를 가정할 수 있습니다.

| 방법 | 정확도 |
|---|---:|
| PK | 60.3% |
| LS | 60.7% |
| C-FP16 RTN | 66.0% |
| C-FP16 SR | 66.0% |
| C-BF16 SR | 66.0% |
| C-GGA | 66.0% |

C-FP16 RTN과 C-GGA의 차이가 0%p이고 신뢰구간이 [−1.5, +1.5]%p라면 비열등성 하한 −2%p를 통과합니다. 다른 보호 조건도 충족하면 WIN입니다.

수정안의 자체 반례 2번은 이때 비열등성 조건이 16비트 주장을 막는다고 설명하지만 실제 규칙은 통과시킵니다. 따라서 다른 문제가 모두 해결돼도 이 반론은 남습니다.

**단독 차단 사유는 이 비열등성 해석입니다.** 동일 일정에서 더 적은 상태 메모리를 쓰는 GGA+PW가 같은 정확도를 달성할 때도 16비트 단계를 필수로 채택할 수 있기 때문입니다.

### 3. 승리한 방법과 배포할 방법이 다를 수 있습니다 — `created by this revision`

> “the cheapest one whose paired difference to the best 16-bit arm has a lower bound ≥ −0.02”

예를 들어 PK 60%, 가장 좋은 SR 65%, 저렴한 FP16 RTN 63.5%이고 RTN과 SR 차이의 하한이 −1.9%p라면, SR은 4%p 개선을 달성하지만 실제 채택 방법은 3.5%p 개선에 그칩니다.

배포 대상 자체가 PK 대비 개선 기준과 보호 조건을 충족해야 합니다.

또한 6방법 × 3상한 × 3시드는 54개 조합입니다. 본문의 약 45 GPU-h는 54개 기준으로 계산하면 맞지만 마지막 산술 설명의 108개와는 일치하지 않습니다. 현재 단가에서 108개라면 약 90.7 GPU-h입니다. 이 차이는 64 GPU-h 한도 준수 여부를 바꿉니다.

**가치는 strong으로 유지합니다.** 기존 방법 중 하나를 고르는 문제에 그치지 않고, 출력 증가에 따라 상태 폭을 먼저 줄이는 배분 원칙이 유효한지 결정하기 때문입니다. 따라서 설계 경로를 열어 둡니다.

## K2 — 이전의 결정적 반론은 해소됐습니다

### 이전 반론에 대한 답변

이전 판정의 핵심은 다음과 같았습니다.

> “공통 FP32 상태를 복원한 교차 실험은 KV 이식의 효과를 식별할 수 있다. 그러나 이력 보존을 결정하는 실제 탐색에서 동일한 역전이 필요하다는 결론은 따르지 않는다.”

수정안은 다음과 같이 변경했습니다.

> “Each path generates its own tokens. Keep its KV, recurrence, convolution history and sampler state.”

> “The native fork comparison is a feasibility and headroom test. It does not determine the end-to-end effect.”

이 변경으로 기존 반례는 WIN을 만족하지 못합니다. 실제 양쪽 경로에서 상태 보호가 각각 12%p 유리하면 공통 후속 방법이 이력별 방법과 같은 성과를 냅니다.

세 번째 공통 방법이 두 이력에서 모두 72%를 달성하는 반례도 막았습니다. 전체 경로 탐색, SPK 및 적격 기존 방법까지 포함한 최종 비교가 이를 뒷받침합니다.

새로 인용한 [StateCake §6.4](https://arxiv.org/html/2612.14411v1)는 GDN 빔 탐색에서 공유 접두부를 활용해 상태 메모리를 5.8배 줄였습니다. 하지만 이 논문이 검증한 대상은 분기 상태의 저장과 계산입니다. 정밀도 이력에 따라 후속 배분을 달리해야 하는지는 여전히 열려 있습니다.

### 남은 문제 — 자연적으로 일치하는 경로의 비율

**`still open`**

이전 판정에서 언급한 적격 문항 수와 분기 지원 여부 가운데, 먼저 확인할 것은 실제 경로의 일치 빈도입니다.

수정안은 일치하는 경로에서만 다른 후속 선택을 적용합니다. 그 밖의 요청에서 두 정책의 행동이 같다면 전체 정확도 개선의 상한은 다음과 같습니다.

\[
\Delta_{\mathrm{전체}}
= p_{\mathrm{일치}}\,
  \Delta_{\mathrm{일치}\mid\mathrm{조건}}
\le p_{\mathrm{일치}}.
\]

따라서 3%p 개선에 필요한 조건은 다음과 같습니다.

| 실제 경로 일치율 | 일치한 경로에서 필요한 정확도 개선 |
|---:|---:|
| 3% | 100%p |
| 5% | 60%p |
| 10% | 30%p |
| 20% | 15%p |
| 50% | 6%p |

수정안이 제시한 비판정용 200문항을 이용하면 저렴하게 첫 판단을 내릴 수 있습니다.

- **0/200 일치**라면 일치율의 단측 95% 정확 상한은 약 1.49%입니다.
- **1/200 일치**라면 약 2.35%입니다.
- **2/200 일치**라면 약 3.11%입니다.

앞의 두 경우에는 일치한 모든 요청을 오답에서 정답으로 바꿔도 목표에 도달하기 어렵습니다. 두 건 이상이면 실제 후속 선택의 회복 가능한 이득까지 계산해 다음 단계 진입 여부를 판단해야 합니다.

두 경로를 각각 200문항에서 16,384토큰까지 생성하더라도 E-0111의 속도 기준 약 0.52 GPU-h입니다. 실제 패킹 속도는 확인되지 않았습니다.

최종 비교의 1,200문항과 불일치율 15% 가정에서는 8개 단측 동시 비교의 오차 폭이 약 2.8%p입니다. 따라서 하한이 3%p를 넘으려면 관측 개선이 대략 5.8%p를 넘어야 합니다. 이 조건까지 고려하면 최초 일치율 측정의 가치가 큽니다.

**단독 차단 사유는 실제 경로의 일치율과 그에 따른 전체 개선 상한입니다.** 이전의 인과 식별 문제는 해결됐으므로 이번에는 PARK가 적절합니다.

```gate
gate:
- id: "K1"
  verdict: REJECT
  class: strong
  pattern: "cannot-fail"
  parent: ""
  missing: ""
  searched: "2026-12-14 이전 심사 검색 재사용: bf16 recurrent state stochastic rounding Qwen3.5 KV cache quantization memory budget long reasoning after:2026-11-15, vLLM mamba_ssm_cache_dtype stochastic rounding bf16 SSM state Nemotron 3 verbosity. 추가 검색: SnapKV-D progressive KV mixed precision eviction decode joint cache quantization fp16 state hybrid Qwen3.5, SnapKV-D KV eviction decoding SnapKV dynamic KV cache memory cap BreadthKV quantization, hybrid recurrent state 16 bit mixed precision progressive cache allocation eviction Gated DeltaNet memory budget joint FP16 before KV2. StateTier v2 표 1과 arXiv:2512.12008v1 방법 및 표 6 확인. 기존 E-0100/0108/0111/0116/0118 기록 재사용."
  nearest: "arXiv:2611.12127 §6 표 3 및 lowbias32 부록, arXiv:2612.07603v2 §5.2 표 1, arXiv:2611.38968 §8, arXiv:2512.12008v1 KV Compression Methods 및 표 6. E-0100 audited hold, E-0111 audited kill, E-0116 provisional, E-0118 p1 미심사 탐색 결과."
  shown: "9B BF16 SR은 70.8%에서 85.6%로 회복했고 StateTier의 9B FP16 실행 상태는 −2.1±0.8%p였다. E-0111은 144.83 MB에서 PK .603과 LS .607을 비교했다. E-0118 p1의 160 MB 차이 −0.6%p와 64 MB PK 불가능 결과는 수정안이 보고한 탐색 결과이며 세 상한의 동일 일정 16비트 비교를 결정하지 않는다. SnapKV-D는 14B MATH500 512토큰 캐시에서 .45 대 전체 캐시 .47을 기록했다. 퇴거가 개입하는 상한의 강한 경쟁 방법이다."
  open: "각 상한에서 출력 증가에 따라 KV3에서 KV2로 전환하기 전에 실행 상태를 16비트로 줄이는 방법이 적격 기존 방법과 동일 일정 GGA+PW보다 실질적으로 유리한가. 실제 채택하는 가장 저렴한 방법도 요구 이득을 달성하는가."
  reason: "이전 '같은 16비트 비용의 주요 경쟁 방법이 최종 비교에서 빠졌다'는 'C-fp16RTN; C-fp16SR; C-bf16SR'로 해소됐다. '정적 KV3+FP32는 상한이 아니다'는 'There is no early stop on a static arm'으로 해소됐다. 한 상한 일반화 문제도 세 상한으로 해소됐다. created by this revision — 'If it is, the 16-bit step is the active ingredient.' PK .603, LS .607, 모든 16비트 방법과 C-GGA .660, C-GGA 대비 차이 구간 [−.015,.015]이면 비열등성 하한 −.02를 통과하면서 더 작은 GGA 상태도 같은 성과를 낸다. 수정안 자체 반례 2의 예상과 실제 WIN 규칙이 반대다. 이 반론만으로도 16비트 단계 채택을 막는다. created by this revision — 'LS (GGA+PW late switch, static KV3)'는 105 MB에서 KV만 109.05 MB이므로 불가능하다. KV2+FP32+conv도 최소 127.01 MB여서 105와 125에서는 퇴거를 포함한 방법이 경쟁 대상이다. created by this revision — 'the cheapest one whose paired difference to the best 16-bit arm has a lower bound ≥ −0.02'는 PK .600, SR .650, RTN .635, RTN−SR 하한 −.019에서 4%p 기준을 달성하지 못한 RTN을 채택한다. 54개 조합의 약 45 GPU-h와 108개 조합의 약 90.7 GPU-h는 64 GPU-h 한도의 서로 다른 쪽에 있다. 제시된 단가와 조합 수는 추정치다."
  contribution: "같은 메모리에서 장문 생성의 정확도를 높이기 위해 상태 폭을 먼저 낮춰야 하는 예산 구간을 결정하고, 유효한 패배에서는 해당 상한의 16비트 전환을 배분 후보에서 제외한다."
  repair: "상한별로 실제 가능한 비교 방법을 확정하고 105 MB의 불가능한 정적 LS를 필수 비교에서 제외한다. 퇴거가 필요한 상한에서는 경쟁 방법의 퇴거 비용과 품질을 포함한다. C-GGA 비열등성으로 16비트가 원인이라는 판정을 내리지 않는다. 동일 일정 C-GGA가 같은 성과를 내면 실제 비용과 성능으로 선택하고 원인 해석은 보조 결과로 옮긴다. 채택하는 방법 자체가 PK 대비 4%p 이득과 적격 경쟁 방법 대비 조건을 충족해야 한다. 선택에 따른 동시 신뢰구간과 상한별 보호 조건을 적용하고 54개 조합 및 추가 검사 비용을 64 GPU-h 안에서 확정한다."
  accept_if: ""
  design: "decision: 출력 증가에 따라 각 메모리 상한에서 KV2 진입보다 16비트 실행 상태 전환을 우선할지 결정한다. rival: FP32를 유지한 점진적 KV와 필요한 퇴거 조합, 동일한 전환 일정에서 더 적은 상태 메모리를 사용하는 GGA+PW, 일반 FP16 반올림. estimand: 상한별 실제 채택 가능한 16비트 방법의 PK 대비 문항별 평균 정확도 이득과 가장 강한 적격 방법 대비 차이. contrast: 556개 MATH 문제와 문제당 3시드, 16,384토큰, 144.83/125/105 MB에서 PK 및 필요한 퇴거 방법, 가능한 LS, C-fp16RTN, C-fp16SR, C-bf16SR, C-GGA를 동일 실행 경로와 64 GPU-h 한도에서 비교한다."
- id: "K2"
  verdict: PARK
  class: strong
  pattern: ""
  parent: ""
  missing: "실제 두 생성 경로가 동일한 토큰·위치·KV 그룹·현재 형식에 자연스럽게 도달하는 빈도로 전체 정확도 3%p 개선이 가능한가. 144.83 MB에서 패킹된 한 문항 검사 후 비판정용 최대 200문항의 두 경로를 강제 일치 없이 생성한다. E-0111 속도 기준 최대 약 0.52 GPU-h이며 패킹 속도는 미측정이다. 일치 경로 밖의 행동이 같은 조건에서 일치율의 단측 95% 상한이 3% 이하이면 이 경로 분리를 중단한다. 0/200이면 상한 1.49%, 1/200이면 약 2.35%다. 상한이 3%를 넘으면 일치한 경로에서 허용된 세 후속 선택의 회복 가능 이득을 계산해 전체 개선 상한이 충분할 때만 다음 비교에 진입한다."
  searched: "2026-12-14 재사용: Qwen3.5 fixed generated prefix KV patching and continuation, StateTier running-state versus checkpoint compression matched reasoning controls, hybrid LLM KV cache transplantation history dependent policy precision allocation crossover state compression. 추가 검색: StateCake hybrid decode path merging history aware search joint KV compression recurrent states precision fork serving December 2026. arXiv:2612.14411v1 §6.4 및 StateTier v2 §5.2 확인. E-0070/0079/0082/0111/0117/0118/0119/0120와 G-0170 기록 재사용."
  nearest: "arXiv:2612.14411v1 §6.4 그림 10, arXiv:2612.07603v2 §§3.1,5.2, arXiv:2607.28495 §4, arXiv:2611.38968 §8. C-0154 E-0070 audited hold, E-0082 method route closed, G-0170/E-0079 graveyard, E-0111 audited kill, E-0117 retired, E-0118 p1 미심사, E-0119/0120 retired."
  shown: "StateCake는 GDN 빔 탐색의 공유 접두부 계산으로 전체 복사 및 OneLA 대비 상태 메모리를 5.8배 줄였다. 실제 배분 이력의 효용을 시험하지 않았다. Stage-Replay에서는 200개 중 166개 생성열이 달라졌지만 순정확도 차이는 1%p였다. E-0070은 과거 KV 복원의 손실 감소를 확인했고 E-0082는 GGA 폭에서 제거 가능한 꼬리가 거의 없었다. E-0111의 결합 일정 −5%p와 E-0118의 다른 상한 결과는 실제 경로별 후속 선택의 이득을 정하지 않는다. G-0170의 재개 조건 중 텍스트와 분리된 자유 생성 효과는 후속 KV 이식으로 별도 검증할 수 있다."
  open: "실제 상한 안에서 자연적으로 일치하는 이력의 빈도와 후속 선택의 이득이 충분해, 동일한 탐색 비용의 최선 공통 선택과 전체 일정 탐색을 상대로 전체 문항에서 3%p를 넘는 정확도 개선을 달성할 수 있는가."
  reason: "이전 반론 '실제 탐색에서 동일한 역전이 필요하다는 결론은 따르지 않는다'는 'Each path generates its own tokens. Keep its KV, recurrence, convolution history and sampler state'와 'The native fork comparison is a feasibility and headroom test. It does not determine the end-to-end effect'로 해소됐다. 실제 두 경로가 모두 상태 보호 +12%p이면 공통 선택이 이긴다. 세 번째 공통 방법이 두 경로에서 모두 .72인 반례도 최종 비교로 배제된다. still open — 이전에 미확인으로 남긴 적격 경로 수가 단독 차단 사유다. 일치하지 않는 요청에서 행동이 같으면 전체 이득은 일치율을 넘을 수 없다. 200문항 검사가 이 필요조건을 저렴하게 판단한다. 최종 1200개 독립 문제와 불일치율 .15의 추정 SE는 1.12%p이며 8개 단측 동시 비교의 폭은 약 2.8%p다. 하한 3%p를 넘기려면 대략 5.8%p의 관측 이득이 필요하다. 8개 최종 방법은 상한당 약 12.5 GPU-h로 추정되며 실제 패킹 속도와 탐색 비용은 측정 전이다."
  contribution: "같은 현재 배분에 도달한 실제 생성 경로를 합치는 탐색이 장문 정확도를 잃는 조건을 밝히고, 유효한 패배에서는 해당 상한과 경로의 이력 추적을 생략해 탐색 비용을 다른 선택에 쓸 수 있다."
  repair: "수정된 실제 경로 비교와 전체 문항 판정은 유지한다. 비판정용 경로 일치율과 허용 후속 선택의 회복 가능 이득을 먼저 측정한다. 이력별 선택 외의 동작이 공통인 범위에서 전체 개선 상한을 계산하고, 충분한 경우에만 실제 패킹 비용과 신규 문항 수를 반영한 최종 비교로 진행한다."
  accept_if: ""
  design: ""
```

```searches
searches:
- {query: "SnapKV-D progressive KV mixed precision eviction decode joint cache quantization fp16 state hybrid Qwen3.5", where: "arXiv / web, 2026-12-14", hits: ["arXiv:2512.12008 Hold Onto That Thought: Assessing KV Cache Compression On Reasoning"], open: "하이브리드 4B에서 16비트 상태 전환과 퇴거를 포함한 점진적 KV 방법의 동일 비용 비교."}
- {query: "StateCake hybrid decode path merging history aware search joint KV compression recurrent states precision fork serving December 2026", where: "arXiv / web, 2026-12-14", hits: ["arXiv:2612.14411 StateCake: Compiling Versioned Recurrent State for Branched LLM Inference"], open: "실제 생성에서 정밀도 이력별 배분을 보존하는 검색의 전체 정확도 이득."}
refs:
- {id: "arXiv:2512.12008", title: "Hold Onto That Thought: Assessing KV Cache Compression On Reasoning", url: "https://arxiv.org/html/2512.12008v1", checked: "2026-12-14"}
- {id: "arXiv:2612.14411", title: "StateCake: Compiling Versioned Recurrent State for Branched LLM Inference", url: "https://arxiv.org/html/2612.14411v1", checked: "2026-12-14"}
papers:
- {id: "arXiv:2512.12008", title: "Hold Onto That Thought: Assessing KV Cache Compression On Reasoning", date: "2025-12", result: "표 6에서 R1-Distill-Qwen14B의 MATH500 정확도는 512토큰 캐시 SnapKV-D .45, H2O .31, 전체 캐시 .47이었다.", assumption: "생성 중 128토큰마다 관찰 창을 이동해 보존할 KV를 선택한다.", endpoint: "추론 모델의 GSM8K 및 MATH500 정확도와 생성 속도.", open: "상태 메모리가 존재하는 하이브리드에서 퇴거와 상태 폭 전환의 공동 배분.", contradicts: ""}
- {id: "arXiv:2612.14411", title: "StateCake: Compiling Versioned Recurrent State for Branched LLM Inference", date: "2026-12", result: "§6.4에서 GDN 빔 탐색의 공유 접두부 처리로 전체 복사 및 OneLA 대비 상태 메모리를 5.8배 줄였고, 가장 넓은 검증 트리에서 전체 상태 스냅숏보다 3.44배 빠르게 검증했다.", assumption: "공유 조상 상태와 분기별 상태 전이 기록을 재사용할 수 있다.", endpoint: "GDN 빔 탐색 및 추측 디코딩에서 상태 메모리와 실행 시간.", open: "이전 압축 이력을 유지하는 배분 방법이 동일 비용에서 최선의 공통 후속 선택보다 정확한가.", contradicts: ""}
```