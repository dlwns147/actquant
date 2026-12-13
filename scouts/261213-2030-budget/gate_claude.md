# 가치 게이트 결과: 배치 261213-2030-budget (K1, K2)

두 후보 모두 채택하지 않았습니다. K1은 결과와 관계없이 다음 행동이 같아서 기각했습니다. K2는 질문 자체는 가치가 있지만 비교 설계에 결함이 있어 수정을 요구하며 기각했습니다.

## K1: 퇴출된 생성 KV의 중간값을 순환 상태가 공급하는가

**반대 논거.** 이 질문이 바꾸려는 결정은 "KV 바이트를 FP32 상태에 넘길 것인가"입니다. 그런데 이 결정은 이미 기록으로 정해져 있습니다.
- 144.83 MB에서 가장 좋은 예산 팔인 PK는 이미 fp32 상태와 progressive KV를 쓰고 있습니다(`experiments/index.md:113`).
- E-0111은 fp32 상태를 GGA+PW로 바꾸는 늦은 전환을 PK와 맞붙여 기각했고, 감사도 통과했습니다.
- E-0108과 E-0100은 fp32 상태가 이기는 경로가 종료 실패(cap)를 줄이는 쪽이라고 보여 줍니다. 8–16K 구간에서 KV4+fp32는 0.85, K3S5는 0.66이고, GGA+PW 상태는 32K에서 −12.8점입니다. 중간값을 전달하는 경로가 아닙니다.

따라서 결과가 어느 쪽이든 다음 행동은 같습니다.
- 이식 효과 차이가 +5%p를 넘으면(WIN), 후보가 명시한 후속 단계는 "FP32 상태+생성 KV 퇴출" 대 "압축 상태+KV 보존"의 동일 바이트 서빙 대결입니다.
- 차이가 +5%p에 못 미쳐도 그 선택지는 종료 경로로 여전히 살아 있으므로, 같은 대결을 직접 돌려야 합니다.

이것이 `cannot-fail` 패턴입니다. 그 대결은 K2를 수정한 설계 그 자체이고, 비용도 약 6–9 GPU-h로 K1의 12–30 GPU-h보다 쌉니다.

**선행 결과.** 같은 모델 Qwen3.5-4B에서 순환 상태만 이식하면 출처 효과의 0.2–3.6%, KV를 이식하면 96–100%가 회복됩니다(arXiv:2609.33093, map 418행). K1이 새로 더하는 것은 "생성된 중간값, 뒤늦게 공개되는 연산, 상태 정밀도"입니다. 이것은 하나의 원인 질문으로, 답이 무엇이든 방법이 바뀌지 않습니다. CHARTER의 목표는 방법이고 이해 자체는 목표가 아니므로, class는 incremental로 판정합니다.

## K2: 하이브리드에서 바이트를 토큰 수(breadth)와 정밀도(depth) 중 어디에 쓸 것인가

**질문의 가치는 있습니다.** 공개된 두 결과가 서로 반대 방향을 가리킵니다.
- BreadthKV는 밀집 모델에서 토큰 수를 늘리는 쪽이 이긴다고 보고합니다(17/18 설정).
- GateSight는 하이브리드에서 10%만 남기고 퇴출해도 98.8%를 유지한다고 보고합니다.
- 다만 하이브리드에서 동일 바이트로 저비트 KV와 맞붙인 결과는 어디에도 없습니다. 2026-12-13에 기록된 조회와 오늘 제가 한 웹 검색 모두에서 찾지 못했습니다.

이 결과는 D1이 어느 축에 투자할지를 바꿉니다. 그래서 class는 moderate입니다.

**설계 결함 (치명적).**
1. **상태 코덱이 혼입되어 있습니다.** 비교 대상인 PK는 fp32 상태를 씁니다(`index.md:113`). 그런데 R-KV 팔은 GGA+PW 상태를 씁니다. 이 상태 코덱 하나가 내부 기록상 가장 큰 손실 요인입니다(E-0100 −12.8점, E-0111 기각). 그러면 R-KV가 지더라도 퇴출 때문인지 상태 압축 때문인지 구분할 수 없습니다. KILL 조건이 말하는 "하이브리드 장출력에서 decode 퇴출 폐기"가 성립하지 않습니다.
2. **곡선의 중간점이 빠져 있습니다.** 상태를 fp32(약 50.33 MB)로 고정하면 KV에 쓸 수 있는 바이트는 약 94.5 MB입니다. 이 바이트로 남길 수 있는 토큰 수는 다음과 같습니다.
   - bf16 KV: 약 2.4K 토큰
   - KV4: 약 8.7K 토큰
   - KV3: 약 11.5K 토큰
   
   R-KV+KV3+fp32 상태는 BreadthKV식 처방, 즉 퇴출과 저정밀도의 혼합입니다. 이 점이 있어야 breadth와 depth 사이 곡선 전체를 PK(전체 토큰을 저정밀도로 보존하는 끝점)와 비교할 수 있습니다.

위 두 가지를 고치면 정밀도는 충분합니다. 1086문항×3시드의 paired 비교에서 신뢰구간 반폭은 약 ±1.8점입니다(후보의 추정치이며, 문항 군집을 고려하면 다소 넓어질 수 있음). 비용도 64 GPU-h 상한 안에 들어갑니다.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "cannot-fail; measurement-only", parent: "", missing: "", searched: "2026-12-13 searches.jsonl 1060 (causal state swap / activation patching, 오늘 배치), 1011·1035 (2611.01909); 2026-12-13 web: arXiv abs 2609.33093", nearest: "arXiv:2609.33093 (map 418): Qwen3.5-4B 검색·갱신·통합에서 상태 이식 0.2–3.6%, KV 이식 96–100% 회복; 내부 E-0111 closed kill(audit pass): fp32→GGA+PW 늦은 전환 < PK(fp32 상태+progressive KV); E-0108/E-0100: fp32 상태의 이득은 종료(cap) 경로", shown: "동일 모델에서 회상은 KV가 운반하며 상태는 거의 운반하지 않음. 고정 예산 최선 팔은 이미 fp32 상태이고 상태 압축 전환은 기각됨", open: "생성 중간값·후발 연산에서의 상태 정밀도 효과. 다만 어느 값이든 다음 행동이 같음", reason: "WIN이면 후보가 명시한 후속 단계가 'FP32 상태+KV 퇴출 vs 압축 상태+KV 보존' 동일 바이트 서빙 대결이고, LOSS여도 fp32 상태는 종료 경로(E-0108 8–16K 0.85 vs 0.66, E-0100 −12.8)로 여전히 유력하므로 같은 대결을 직접 돌려야 함. 그 대결(수정된 K2, 약 6–9 GPU-h)이 K1(12–30 GPU-h)보다 싸고 결정을 직접 내림. 이식 효과는 방법 선택을 바꾸지 않는 원인 측정이며 CHARTER의 목표는 방법임", contribution: "고정 하이브리드에서 FP32 순환 상태가 퇴출된 생성 중간값의 일부를 전달하며 저비트 상태는 그 전달을 약화시킨다(방법 선택을 바꾸지 않는 메커니즘 서술)", repair: "이식 시험을 독립 질문으로 두지 말 것. 결정은 K2 수정판(fp32 상태 고정, R-KV×{bf16,KV4,KV3} vs PK, 동일 피크 바이트)이 내림. 이식은 그 대결에서 R-KV가 이길 때 원인을 읽는 보조 측정으로만 붙일 것", accept_if: ""}
- {id: "K2", verdict: REJECT, class: moderate, pattern: "strawman-rival (state codec confound)", parent: "", missing: "", searched: "2026-12-13 searches.jsonl 1064–1068 (BreadthKV abs, R-KV hybrid, hybrid eviction compensates, GateSight abs), 949 (2612.00550); 2026-12-13 web: 'hybrid linear attention model KV cache eviction versus quantization equal memory long reasoning Qwen3.5 2026' (ThinKV, ARKV, HqeKV, 2512.12008 — 모두 밀집 모델이거나 하이브리드 동일 바이트 비교 없음); arXiv abs 2610.14754v2", nearest: "arXiv:2610.05685 BreadthKV (map 315): 밀집 Qwen3-8B 등에서 'more tokens at lower precision' > eviction alone 17/18, AIME 최저 예산 cap 91% vs 40%; arXiv:2610.14754v2 GateSight: Qwen3.8 하이브리드에서 10% 보존 시 최대 98.8%, 양자화 비교 없음; 내부: 퇴출 실험 없음, PK = fp32 상태 + progressive KV (index 113, E-0111)", shown: "밀집 모델에서는 breadth 우위, 하이브리드에서는 퇴출이 거의 무손실(양자화와 미비교). 하이브리드에서 동일 바이트로 퇴출 vs 저비트 KV를 비교한 결과는 없음", open: "Qwen3.5-4B W4, 144.83 MB, 16K MATH에서 fp32 상태를 고정했을 때 R-KV(bf16/KV4/KV3) − PK ≥ +3점인가", reason: "R-KV 팔은 GGA+PW 상태, PK는 fp32 상태. 상태 코덱은 내부 기록상 최대 손실원(E-0100 −12.8, E-0111 기각)이므로 R-KV가 져도 퇴출 탓인지 상태 압축 탓인지 분리 불가. KILL('decode 퇴출 폐기')은 R-KV+KV4+fp32 상태(약 8.7K 토큰 보존)가 PK를 이기는 경우에도 발동할 수 있어 잘못된 폐기를 낳음. 또 BreadthKV식 중간점(퇴출+KV3)이 없어 breadth/depth 곡선을 판정하지 못함", contribution: "하이브리드 Qwen3.5-4B에서 동일 시퀀스당 바이트 기준으로, 고정밀 decode 퇴출이 전체 토큰 저비트 progressive KV를 장추론에서 이기는지(밀집 BreadthKV 순서의 역전 여부)를 판정하고, 이에 따라 D1의 할당 축을 정한다", repair: "상태를 PK와 같은 fp32로 고정(약 50.33 MB, KV에 약 94.5 MB). 팔은 R-KV×{bf16 약 2.4K 토큰, KV4 약 8.7K, KV3 약 11.5K} vs PK(기존 E-0111 행). WIN = 최선 퇴출 팔 − PK ≥ +3, paired 하한 > 0, A0 길이 구간별 −3 초과 손실 없음. KILL은 세 팔 모두 상한 < +3일 때만이며 범위는 'fp32 상태 하 decode 퇴출'. GGA+PW 상태 팔은 선택 사항으로 두되 PK와의 대비에는 쓰지 말 것. 퇴출 점수 버퍼와 bf16 창은 바이트에 포함", accept_if: "re-gate: 위 수정 반영 후 상태 정밀도가 모든 팔에서 PK와 같고, 세 보존 수준 팔이 모두 동일 피크 바이트에 있는지 확인"}
```

```searches
searches:
- {query: "hybrid linear attention model KV cache eviction versus quantization equal memory long reasoning Qwen3.5 2026", where: "web", found: ["arXiv:2510.01290 ThinKV", "arXiv:2512.12008 Hold Onto That Thought", "arXiv:2603.08727 ARKV", "ACL Findings 2026.201 HqeKV"], conclusion: "모두 밀집 모델 또는 장입력; 하이브리드에서 동일 바이트로 퇴출 vs 양자화를 장추론에 비교한 결과 없음", date: "2026-12-13", batch: "scouts/261213-2030-budget", by: "claude"}
refs: []
papers: []
```

Sources:
- [ThinKV (arXiv:2510.01290)](https://arxiv.org/html/2510.01290v1)
- [Hold Onto That Thought (arXiv:2512.12008)](https://arxiv.org/html/2512.12008v1)
- [ARKV (arXiv:2603.08727)](https://arxiv.org/html/2603.08727v1)
- [HqeKV (ACL Findings 2026)](https://aclanthology.org/2026.findings-acl.201/)
- [GateSight (arXiv:2610.14754v2)](https://arxiv.org/abs/2610.14754v2)
- [How Linear Attention Remembers (arXiv:2609.33093)](https://arxiv.org/abs/2609.33093)
