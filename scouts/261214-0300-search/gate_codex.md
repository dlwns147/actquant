두 후보 모두 **REJECT**입니다. 기존 연구와 중복돼서가 아니라, 제안한 승리 조건을 충족해도 실제 배분 결정을 잘못 내릴 수 있기 때문입니다.

| 후보 | 가치 | 판정 | 결정적 문제 |
|---|---|---|---|
| K1 | strong | REJECT | 같은 메모리를 쓰는 FP16 일반 반올림이 더 좋아도 확률 반올림을 채택할 수 있음 |
| K2 | strong | REJECT | 인위적으로 복원한 상태에서만 순위가 뒤집혀도 실제 탐색에 이력을 보존하도록 결정함 |

### K1

[Lost in Rounding §6, 표 3](https://arxiv.org/html/2611.12127v1)은 Qwen3.5-9B에서 BF16 일반 반올림의 정확도 70.8%를 정수 해시 기반 확률 반올림으로 85.6%까지 복구했습니다. 그러나 [StateTier §5.2, 표 1](https://arxiv.org/html/2612.07603v1)에서는 같은 모델의 MATH-500에서 FP16 상태의 손실이 2.1%p, BF16은 11.1%p였습니다. 따라서 **FP16 자체로 충분하다**는 경쟁 설명이 살아 있습니다.

예를 들어 PK 60.3%, LS 60.7%, C 66%, 동일 전환 일정의 FP16 일반 반올림 69%라면, 신뢰구간과 보호 조건까지 충족할 경우 현재 규칙은 C를 채택합니다. 실제로 선택해야 할 방법은 마지막 방법입니다. 1단계의 정적 KV3 비교로는 이 순위를 알 수 없습니다.

또한 무제한 정적 KV3+FP32는 점진적으로 높은 KV 정밀도를 유지하는 C의 수학적 상한이 아닙니다. 이 값으로 조기 종료하면 유효한 방법을 폐기할 수 있습니다.

### K2

[E-0070의 외부 비교 대상인 Stage-Replay §4](https://arxiv.org/html/2607.28495v1)는 동일한 토큰에서도 KV 이식으로 생성 결과가 달라질 수 있음을 보여줍니다. [StateTier §3.1](https://arxiv.org/html/2612.07603v1)은 실행 중 상태에 누적되는 오차를 설명합니다. 두 효과가 함께 있는 실제 경로에서는 제안한 복원 실험과 다른 결과가 나올 수 있습니다.

구체적으로 상태 보호의 정확도 우위를 다음처럼 가정할 수 있습니다.

| KV 생성 이력 | 공통 FP32 상태로 복원 | 실제 경로의 상태 유지 |
|---|---:|---:|
| FP32 | +12%p | +12%p |
| GGA+PW | −12%p | +12%p |

왼쪽은 두 예산 모두에서 WIN이 가능합니다. 오른쪽에서는 항상 상태를 보호하면 됩니다. 따라서 KV 행의 인과적 효과를 분리하는 실험은 유용하지만, 실제 탐색에서 경로를 합쳐도 되는지를 단독으로 결정하지는 못합니다.

두 후보 모두 새 비교 자체는 기존 기록에 없습니다. 아래 판정은 정밀도 부족이나 선행 연구에 의한 종결을 근거로 삼지 않았습니다.

```gate
gate:
- id: "K1"
  verdict: REJECT
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-14 재사용: 'bf16 recurrent state stochastic rounding Qwen3.5 KV cache quantization memory budget long reasoning after:2026-11-15', 'vLLM mamba_ssm_cache_dtype stochastic rounding bf16 SSM state Nemotron 3 verbosity'. 2026-12-13 재사용: 'Lost in Rounding stochastic rounding long generation recurrent state arXiv 2611.12127'. 2026-12-14 추가 검색: Gated DeltaNet FP16 stochastic rounding progressive demotion KV precision ladder, hybrid adaptive precision joint allocation after:2026-12-10, vLLM GDN fp16 stochastic rounding. 내부 검색: stochastic rounding, Weyl, dither, bf16 state, progressive KV, late switch, 144.83, 관련 실험 번호."
  nearest: "arXiv:2611.12127 §6 표 3 및 부록의 lowbias32 구현, arXiv:2612.07603 §5.2 표 1, arXiv:2611.38968 §§4.2,8, vllm/config/mamba.py enable_stochastic_rounding. E-0100 audited hold, E-0111 audited kill, E-0064 audited hold, E-0067/E-0072 done, E-0079 done, G-0170 graveyard."
  shown: "Lost in Rounding의 9B BF16 정수 해시 SR은 일반 반올림 70.8%에서 FP32와 같은 85.6%로 복구했다. StateTier의 9B MATH-500에서는 FP16 실행 상태가 FP32 대비 −2.1±0.8%p, BF16은 −11.1±1.2%p였다. HybridQuant §8은 극저비트 KV에 앞서 오차 피드백을 동반한 상태 압축도 권고하며 긴 문맥에서는 KV 우선 압축을 권고한다. E-0100의 4B 32K 400문항은 KV4+FP32 .780, BF16 .542이나 반올림 구현은 제공 기록에서 확인되지 않는다. E-0111은 144.83 MB에서 PK .603과 GGA+PW 전환 LS .607을 비교해 LS를 폐기했다. 16비트 SR 전환은 시험하지 않았다. E-0064/67/72의 저비트 정수 결과도 이를 종결하지 않는다."
  open: "4B W4에서 여러 상한별로 출력이 길어질 때 16비트 상태 전환이 KV2 진입보다 유리한가. 동일한 전환 일정과 비용에서 FP16 일반 반올림, FP16 SR, BF16 SR 중 어느 방법을 선택해야 하는가."
  reason: "같은 16비트 비용의 주요 경쟁 방법이 최종 비교에서 빠졌다. PK .603, LS .607, C .660, 동일 일정 FP16 일반 반올림 .690이면 나머지 조건과 신뢰구간을 만족하면서 C가 WIN할 수 있으나 채택할 방법은 일반 반올림이다. 정적 KV3에서만 이를 비교해도 점진적 일정의 순위를 정할 수 없다. 또한 정적 KV3+FP32는 초기 KV 정밀도가 더 높은 C의 상한이 아니다. 두 방법의 문항별 정답 포함 관계가 없어 정적 방법의 이득이 .04 미만이어도 C의 이득은 .04 이상일 수 있다. 556개 문제와 3개 시드의 독립 단위는 556개이며 PK-LS의 ±.024는 C-PK의 측정 정밀도가 아니다. 후보의 8 GPU-h는 64 GPU-h 이내의 추정치다. 이 판정은 정밀도 기각이 아니다. 한 상한의 결과로 모든 상한의 순서를 결정하는 규칙도 D-094에 맞지 않는다."
  contribution: "긴 추론에서 16비트 실행 상태로 확보한 메모리가 KV2 진입을 늦춰 정확도를 높이는 예산 구간을 밝히면 하이브리드 공동 배분의 압축 순서를 바꿀 수 있고, 패배하면 해당 예산 구간에서 이 상태 전환을 폐기할 수 있다."
  repair: "최종 비교에 동일한 점진적 일정의 FP16 일반 반올림을 포함하고, 문헌에서 직접 성공한 BF16 SR도 같은 비용의 후보로 취급한다. 방법 선택은 예산별 최선의 16비트 전환과 PK·LS 및 적격 기존 방법의 비교로 결정한다. SR의 원인 해석은 보조 결과로 유지한다. 정적 KV3+FP32에 의한 조기 종료를 제거하고, 여러 상한에서 실제 전환 가능 구간과 선택 결과를 판정한다. 1개 상한의 패배로 다른 상태 폭까지 폐기하지 않는다."
  accept_if: ""
  design: ""
- id: "K2"
  verdict: REJECT
  class: strong
  pattern: "cannot-fail"
  parent: ""
  missing: ""
  searched: "2026-12-14 재사용: 'Qwen3.5 fixed generated prefix KV patching and continuation', 'StateTier running-state versus checkpoint compression, matched reasoning controls'. 2026-12-13 재사용: 'live running recurrent state KV cache joint hybrid quantization long reasoning Qwen3.5 replay regeneration checkpoints StateTier'. 2026-12-14 추가 검색: hybrid LLM KV cache transplantation history dependent policy precision allocation crossover state compression, KV cache transplantation recurrent hybrid compression path dependence quantization policy after:2026-12-09. 내부 검색: KV-carried, KV-mediated, release, state tail, KV transplant, cache patching, write history, path dependence, late switch, E-0070/79/82/111/117/119/120."
  nearest: "arXiv:2612.07603 §§3.1,5.2 표 1, arXiv:2607.28495 §4 및 양방향 이식 실험, arXiv:2611.38968 §§4.2,8. C-0154 E-0070 audited hold, E-0082 done method route closed, C-0160 G-0170 graveyard/E-0079 done, E-0111 audited kill, E-0117 retired, E-0119 pilot fail, E-0120 retired."
  shown: "E-0070의 4B 345문서에서 과거 KV 복원은 PG-19 .0056, FreeLaw .0041 nats를 회복했다. E-0082의 64문서에서는 GGA@44 폭으로 24개 층 모두 제거 가능한 꼬리가 거의 없었고 재배분은 악화됐다. G-0170은 고정 텍스트의 KV2 손실 .0122 중 깨끗한 행의 2비트 읽기만으로 .0121을 설명했다. 재개 조건은 텍스트와 분리한 자유 생성 효과를 감당 가능한 정밀도로 관측하거나 상속 손실이 .02 nats를 넘는 모델이다. K2의 자유 생성 교차 비교는 첫 조건을 겨냥하지만 아직 입증하지 않았다. E-0111의 결합 일정 −5.0%p는 전체 일정 효과다. E-0119/120은 반대 방향인 KV 손상이 상태에 남는지를 시험했다. Stage-Replay는 BF16 200문항 중 166개 생성열과 20개 정오가 달라졌지만 순정확도 차이는 1%p였다. StateTier는 반복 상태 반올림과 일회성 체크포인트 압축을 구별했다. 어느 결과도 다음 배분 순위의 역전을 시험하지 않았다."
  open: "실제로 상한 안에서 도달하는 두 이력이 같은 길이와 현재 형식에 도달했을 때 최선의 후속 선택이 달라지는가. 그 차이가 KV 행에 남은 과거 상태 압축의 영향으로 재현되는가."
  reason: "공통 FP32 상태를 복원한 교차 실험은 KV 이식의 효과를 식별할 수 있다. 그러나 이력 보존을 결정하는 실제 탐색에서 동일한 역전이 필요하다는 결론은 따르지 않는다. 상태 보호 우위가 복원된 FP32·GGA 생성 행에서 각각 +12와 −12%p이고 실제 두 경로에서는 각각 +12와 +12%p인 경우를 보라. GGA 경로에 남은 실행 상태 오차와 후속 압축의 상호작용이 24%p이면 이 결과가 가능하다. 두 예산의 제안 WIN과 복사·비용 검사를 전부 통과해도 실제 경로에서는 항상 상태 보호가 최선이다. 반대로 복원으로 실제 역전을 지울 수도 있다. 균등 개입에서 절반의 작은 우위를 쓰는 계산 자체는 맞다. 600개 독립 문제와 불일치율 .15 가정이면 SE 약 1.58%p, 두 단측 동시 95% 정규 근사 오차 약 3.10%p로 10%p 효과는 판별 가능한 계획이다. 두 예산 14–20 GPU-h도 가짜 양자화 속도 기반 추정이다. 신규 적격 문항 수와 패킹 속도는 기록에 없으나 이를 확인해도 식별 문제는 남는다."
  contribution: "동일한 현재 배분으로 합쳐지는 실제 경로에서 과거 KV 생성 방식이 최적 후속 배분을 뒤집는다면 공동 탐색이 보존해야 할 정보를 바꾸며, 유효한 패배는 해당 두 경로와 예산에서 이력을 별도로 추적할 근거를 없앤다."
  repair: "같은 현재 형식에 도달하는 비용상 가능한 원래 두 경로에서 각 후속 선택의 순위를 먼저 판정한다. 공통 실행 상태와 KV 행 교환은 그 순위 변화가 KV를 통해 전달되는지 확인하는 별도 개입으로 유지한다. 실제 경로에서 역전이 없으면 복원 실험만으로 탐색 이력 보존을 채택하지 않는다. 복원된 상태가 실제 탐색의 허용 연산이라면 그 복원 비용과 도달 가능성을 포함해 직접 해당 탐색을 비교한다. 이후 적격 문제 수와 패킹된 분기 비용을 확인한다."
  accept_if: ""
  design: ""
```

```searches
searches:
- {query: "Gated DeltaNet FP16 stochastic rounding progressive demotion KV precision ladder 2026 December hybrid serving cache Qwen3.5", where: "web / arXiv, 2026-12-14", hits: ["arXiv:2611.12127 Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"], open: "여러 상한에서 FP16 일반 반올림과 SR을 동일한 점진적 KV 일정으로 비교한 결과는 확인하지 못했다."}
- {query: "hybrid LLM KV cache transplantation history dependent policy precision allocation crossover state compression December 2026", where: "web / arXiv, 2026-12-14", hits: ["arXiv:2607.28495 Stage-Replay Divergence Follows the KV Cache: Fixed-Prefix Precision Controls and Bidirectional Cache Transplantation", "arXiv:2612.07603 Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving"], open: "실제 상태 압축 경로와 공통 상태로 복원한 KV 이식 경로에서 후속 배분 순위가 함께 뒤집히는지는 미검증이다."}
- {query: "site:arxiv.org after:2026-12-10 recurrent state KV hybrid quantization adaptive precision GDN joint allocation", where: "web / arXiv, 2026-12-14", hits: [], open: "기록의 최근 검색 이후 두 비교를 직접 종결하는 추가 논문은 확인하지 못했다."}
- {query: "site:github.com vllm enable_stochastic_rounding GDN fp16 mamba state triton stochastic rounding", where: "GitHub, 2026-12-14", hits: ["vllm-project/vllm vllm/config/mamba.py"], open: "FP16 SSM 캐시 설정은 확인했다. 후보의 vLLM 0.35 GDN 실행 경로에서 단계별 전환과 정수 해시 SR을 지원하는지는 별도 확인이 필요하다."}
refs:
- {id: "vllm-project/vllm:mamba-config", title: "vllm/vllm/config/mamba.py at main · vllm-project/vllm · GitHub", url: "https://github.com/vllm-project/vllm/blob/main/vllm/config/mamba.py", checked: "2026-12-14"}
papers: []
```