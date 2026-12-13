**최종 재심은 K2에 대해 REJECT · strong입니다.** 상태 정밀도 혼입은 해결됐습니다. 남은 결정적 문제는 보정으로 선택한 방법이 PK를 이겨도, 더 적은 토큰에 더 많은 비트를 쓰는 전략이 이겼다고 판정할 수 없다는 점입니다. 기존 비교군과 실행량을 유지하면서 판정 규칙을 고칠 수 있어 `accept_if`에 수용 조건을 명시했습니다.

### K1 — 독립 질문 철회 수용

두 게이트의 기존 반론에 모두 답했습니다.

| 기존 반론 | 수정안과 재판정 |
|---|---|
| Codex — “부분 정보에 따른 상대 로짓 이동은 남는다.” | “전체 자유 출력에서 두 결과가 모두 정확히 일치하는 비율”과 동일 속성 내 균형 배치를 도입했습니다. 기존 홀짝 반례를 차단합니다. |
| Claude — “이식 효과는 방법 선택을 바꾸지 않는 원인 측정” | “상태 이식 시험을 독립적인 방법 선택 기준에서 제외한다.” 독립 질문을 철회하고 실제 정책 선택에 영향을 줄 때만 보조 분석으로 되살리는 조건이 타당합니다. |

[2609.33093 §4.1](https://arxiv.org/html/2609.33093v1)은 생성 중간값의 후속 계산을 직접 검증하지 않았습니다. E-0111도 이식 효과를 판정하지 않았습니다. 따라서 기존 질문의 과학적 답이 확정됐다고 기록할 근거는 없습니다.

K1 아래 제시된 새 R-KV 대결은 **기존 구현 중 배포 구성을 고르는 질문으로 한정하면 incremental**입니다. 물리 페이지 회수, [Random Attention 공개 구현](https://github.com/SalesforceAIResearch/Random-Attention), [SealKV 플러그인](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/main/sealkv_vllm/README.md)의 적격성 검사는 K2의 후속 배포 검증에 유용합니다. 별도 질문으로 채택하지 않습니다.

### K2 — 기존 반론별 판정

| 기존 반론 | 수정안 | 판정 |
|---|---|---|
| 양쪽 게이트 — “PK는 FP32 상태이고 두 퇴출군은 GGA+PW다.” | “all main arms use fp32 state” | 해결. 조건부 Stage 3 역시 주 비교에서 분리했습니다. |
| 양쪽 게이트 — “BreadthKV식 중간점(퇴출+KV3)이 없어” | “b∈{16,4,3,2}” 및 60문항 보정 | 비교군 추가는 해결. 주 판정에서 이 곡선을 사용하는 방식은 미해결입니다. |
| Codex — “GateSight까지 폐기할 수 없다.” | “It does not cover state-signal scorers such as GateSight” | 해결. 공개 구현을 추가 검색했으나 확인하지 못했습니다. 제한된 폐기 결론을 허용합니다. |
| Codex — “프롬프트, 잔여 창, 버퍼, 점수 작업 공간까지 포함” | “budget deducts the bf16 window, the 128-step eviction buffer, the score workspace and the prompt” | 회계 원칙은 해결. 연구 단계의 마스크 구현은 D-088에 부합합니다. 실제 보존량은 아직 확정되지 않았습니다. |
| Claude — “KILL은 세 팔 모두 상한 < +3일 때만” | “upper bound < +3 for the primary arm, and (if the R-KV arm was run) its upper bound < +3 too” | 미해결. 측정한 다른 비트 폭이 이기는 경우가 남습니다. |
| Codex — 문항 단위 대응 추론 | “cluster by item” | 단위는 해결. PK 행만으로 신규 군과의 대응 분산을 계산한다는 부분은 성립하지 않습니다. |

### 판정을 결정하는 반론

**1. `still open` — 가장 중요한 반론. WIN과 연구 질문의 방향이 일치하지 않습니다.**

수정안의 주 추정량은 “[SnapKV-D with calibrated b] − PK”입니다. 다음은 보정으로 2비트가 선택되고 모든 비용 및 길이 조건이 통과하는 가상 결과입니다.

| 팔 | 정답률 |
|---|---:|
| PK | 73.6% |
| SnapKV-D 2비트 | 78.0% |
| SnapKV-D 3비트 | 74.0% |
| SnapKV-D 4비트 | 70.0% |
| SnapKV-D 16비트 | 59.0% |

주 비교의 신뢰구간 하한이 0보다 크면 WIN입니다. 동시에 더 많은 토큰을 낮은 정밀도로 유지할수록 정확도가 높습니다. 후보가 경쟁 설명으로 설정한 M1이 맞아도 WIN입니다.

[원 논문 §3·§5.1–5.2](https://arxiv.org/html/2610.05685v1)에서 BreadthKV는 양자화와 퇴출을 결합하며, 최적 폭이 예산과 모델에 따라 달라진다고 보고합니다. 따라서 BreadthKV 방식이 PK를 이기는 결과 자체로 밀집 모델에서 관측한 순서의 역전을 주장할 수 없습니다.

이 반론 하나만 남아도 채택을 막습니다. 잘못된 결론은 D1에서 고정밀 소수 보존을 우선 개발하도록 만들 수 있습니다.

**2. `created by this revision` — 보정 실패가 전략 폐기로 이어집니다.**

수정 조항은 “only the arm picked by calibration enters WIN, and the other b are the curve”입니다.

60문항에서 2비트를 선택했으나 본 평가에서 2비트와 R-KV가 각각 72%, 73%, 4비트가 80%라면 현재 KILL은 발동할 수 있습니다. 동일 실험에서 고정밀 퇴출의 유망한 결과를 직접 관측하고도 해당 축을 폐기하게 됩니다. 기존 곡선에 동시 신뢰구간을 적용하면 이 오류를 막을 수 있습니다.

**3. `created by this revision` — PK 단독 자료에서 대응 정밀도를 계산할 수 없습니다.**

문제 조항은 “From the E-0111 PK per-unit rows compute the paired half-width”입니다.

문항별 차이를 \(D_i=\overline{Y}_{i,\mathrm{new}}-\overline{Y}_{i,\mathrm{PK}}\)로 두면 반폭은 대략 \(1.96s_D/\sqrt{1086}\)입니다. PK의 개별 결과만으로 신규 결과와의 공분산을 알 수 없습니다. 동일한 PK 행에 신규 군이 완전히 일치하는 경우와 자주 뒤집히는 경우가 모두 가능합니다.

3%p 반폭을 얻으려면 단일 대비에서 \(s_D\leq0.504\)가 필요합니다. 기존의 25% 불일치 가정에 따른 ±1.72–2.97%p는 여전히 투영치입니다. 실제 대응 행은 **missing in packet**입니다. 이를 근거로 8K 이상 문항으로 모집단을 변경하면 당초 전체 문항에 대한 배포 선택이 달라집니다. 이미 예정된 Stage 1 대응 결과를 사용하면 추가 실행 없이 수정할 수 있습니다.

### 비용과 신규성

- FP32 상태를 제외한 공간은 약 94.50 MB입니다. 16비트 KV의 순수 페이로드는 토큰당 32,768 B입니다. K2의 39.4 KB는 실효 비용 추정치이므로 코덱별 실제 보존량과 구분해야 합니다.
- [BreadthKV 식 (1)](https://arxiv.org/html/2610.05685v1)은 64토큰 그룹과 평균 160토큰의 FP16 꼬리를 가정하며, 원문도 목표 예산과 약 5% 차이를 허용합니다. 이번 g128 하드캡에는 해당 식을 그대로 사용할 수 없습니다.
- 수정안의 3,000 tok/s 가정에서 주 비교 3시드, R-KV 3시드, 곡선 4개 각 1시드, 보정 720개 출력을 모두 16,384토큰까지 생성해도 약 17.6 GPU-h입니다. 조건부 상태군 3시드 약 4.9 GPU-h를 더하면 약 22.5 GPU-h입니다. 실측 처리량, 추가 평가 및 구현 검증 비용은 빠진 투영치입니다. 현재 자료로 64 GPU-h 초과를 이유로 기각하지 않습니다.
- [GateSight 표 3](https://arxiv.org/html/2610.14754v2), BreadthKV, E-0111 중 어느 것도 Qwen3.5-4B W4에서 144.83 MB와 FP32 상태를 고정한 보존량·정밀도 곡선을 판정하지 않았습니다. 이 비교가 실제로 어느 방향에 메모리를 배정할지 결정한다면 질문의 가치는 **strong**입니다. 보정된 기존 구성 하나가 PK보다 좋은지만 남기면 **incremental**입니다.

```gate
gate:
- id: "K2"
  verdict: REJECT
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-13 기존 검색 재사용: searches.jsonl 1054 'arxiv R-KV 2505.24133 LazyEviction 2506.15969 Random Attention 2609.03430 long reasoning cache eviction KV output accuracy', 1066 'R-KV redundancy-aware KV eviction reasoning hybrid Qwen3.5 Gated DeltaNet decode eviction long chain-of-thought', 1067 'KV cache eviction hybrid linear attention model recurrent state compensates evicted tokens reasoning decode 2026', 1068 'arXiv 2610.14754 abstract (GateSight)'. 2026-12-10 재사용: 'SealKV / OSCAR / TurboQuant 2-bit KV on Qwen3.5 hybrid'. 2026-12-13 수정분 추가 검색: 'SnapKV-D Qwen3.5 calibrated 2 bits hybrid progressive decode KIVI eviction', 'GateSight KV eviction github release GDN hybrid code'. BreadthKV 식 (1), Random Attention 및 SealKV 공개 구현 확인. 이전 HISTORY, experiments/index, claims, graveyard, outcomes 및 literature 검색 재사용."
  nearest: "arXiv:2610.05685 §3 Eq.(1), §5.1 Table 2, §5.2, arXiv:2610.14754v2 Table 3, arXiv:2505.24133v4 §3.4 및 Fig.4. 내부 E-0111 closed kill audit pass, O-new-1~3, E-0100 audited hold, E-0097 audited kill / G-0171, E-0079 done / G-0170."
  shown: "BreadthKV는 dense 세 모델에서 양자화와 퇴출을 결합하고 폭을 보정하여 최선의 순수 퇴출보다 17/18 조건에서 이겼다. 헤드별 KV 예산을 사용하며 원래 용량 식은 약 5%의 오차를 허용한다. GateSight는 Qwen3.8-27B AIME 32K 온라인 생성에서 4K/3K/2K 보존 시 93.3/91.7/86.7%, 전체 KV 95%를 보고했으나 동일 바이트의 정밀도 곡선은 없다. E-0111은 144.83 MB에서 후기 상태 전환이 FP32 상태의 PK를 이기지 못함을 확인했다. 기존 정책 전환의 여유가 작다는 관측과 점수 변경의 실패는 생성 KV 퇴출을 판정하지 않았다. G-0170 및 G-0171의 기존 원인설이나 점수 선택을 부활시키는 질문도 아니다."
  open: "Qwen3.5-4B W4, 144.83 MB, FP32 상태, 16K MATH에서 실제로 더 적은 생성 토큰을 더 높은 정밀도로 유지하는 방식이 전체 보존 PK 및 더 낮은 정밀도의 다수 보존 방식보다 유의하게 우수한가. 이 판단에 따라 D1의 생성 KV 배정 방향을 바꿀 것인가."
  reason: "still open — 단독으로 채택을 막는 반론은 주 비교가 보존량과 정밀도의 방향을 판정하지 못한다는 점이다. 기존의 상태 혼입은 'all main arms use fp32 state'로 해결됐고 BreadthKV 중간점도 추가됐다. 그러나 PK 73.6%, 보정된 b2 78%, b3 74%, b4 70%, b16 59%라면 모든 길이와 비용 조건에서 WIN이 가능하면서 다수 보존이 우세하다. 고정밀 소수 보존을 선택하면 오판이다. created by this revision — 'only the arm picked by calibration enters WIN' 때문에 보정된 b2와 해당 R-KV가 지고 측정한 b4가 80%여도 퇴출을 폐기할 수 있다. created by this revision — 'From the E-0111 PK per-unit rows compute the paired half-width'는 신규 군과의 공분산을 알 수 없어 불가능하다. 이를 근거로 8K 이상으로 모집단을 바꾸면 전체 배포 결정을 잘못 바꾼다. 단일 대비 3%p 반폭에는 문항별 대응차 SD≤0.504가 필요하다. 대응 자료는 missing in packet이다. 기존 25% 불일치 가정의 반폭은 ±1.72–2.97%p 투영치다. 3000 tok/s에서 보정과 조건부 상태군을 포함한 명시된 생성량은 약 22.5 GPU-h 투영치이며 비용 기각은 아니다."
  contribution: "동일한 활성 상태와 엄격한 KV 바이트 한도에서 하이브리드 장추론의 정확도를 높이려면 토큰 보존량과 정밀도 중 어느 쪽을 우선해야 하는지 판정한다. 유효한 음성 결과는 시험한 퇴출 규칙과 정밀도 범위에서 고정밀 소수 보존으로의 전환을 폐기한다."
  repair: "기존 4개 비트 폭의 대응 곡선을 주 판정에 포함하고 보정 방법의 우열과 보존량·정밀도 방향의 우열을 분리하라. 모든 평가한 작동점의 결과가 폐기 결론에 반영되도록 하고 PK 단독 자료에 의한 모집단 변경을 제거하라."
  accept_if: "FP32 상태, 144.83 MB, E-0111의 1086문항, 16,384토큰 상한과 기존에 계획한 팔·시드·실행량을 유지한다. PK 단독 행에서는 대상 문항 수와 길이 분포만 확인하고 대응 반폭은 예정된 Stage 1 이후 실제 문항별 대응차로 계산한다. 주 모집단은 전체 1086문항으로 고정한다. 동일한 시드가 있는 기존 b=2,3,4,16 곡선과 PK를 문항별로 짝지어 사전 지정한 대비의 동시 95% 신뢰구간을 산출한다. 각 팔의 실제 보존량과 유효 정밀도는 g128 코덱, 프롬프트, 잔여 창, 퇴출 버퍼, 점수 작업 공간을 포함한 독립 바이트 감사로 확정한다. 고정밀 소수 보존의 WIN은 실제로 더 적은 생성 토큰을 유지하는 고정밀 팔이 PK와 더 많은 토큰을 유지하는 모든 저정밀 곡선 팔보다 각각 3%p 이상 높고 동시 하한이 각각 0보다 크며 기존 길이 구간 손실 및 비용 조건을 통과할 때만 선언한다. 보정된 SnapKV-D 대 PK의 3시드 결과는 해당 배포 레시피의 우열을 판정하며 단독으로 보존량·정밀도 순서의 역전을 선언하지 않는다. KILL은 시험한 모든 해당 고정밀 작동점에서 최선의 다수 보존 대안 대비 개선의 동시 상한이 +3%p 미만일 때만 선언하고 R-KV는 실제 평가한 비트 폭에 한정한다. 미실행 팔은 폐기하지 않는다. 나머지는 미결로 기록하고 8K 이상 부분집합의 결과로 전체 판정을 대체하지 않는다. 상태 신호 기반 퇴출, 다른 예산, 다른 상태 코덱 및 순환 상태가 퇴출 정보를 대체한다는 인과 주장은 이 판정에서 제외한다."
```

```searches
searches:
- date: "2026-12-13"
  query: "SnapKV-D Qwen3.5 calibrated 2 bits hybrid progressive decode KIVI eviction before:2026-12-14"
  where: "Web 및 arXiv:2610.05685 §3 Eq.(1), §5.1–5.2"
  found: ["arXiv:2610.05685"]
  conclusion: "원래 용량 식은 g64와 평균 FP16 꼬리를 사용하고 약 5%의 예산 오차를 허용한다. Qwen3.5-4B의 동일 FP32 상태와 하드캡에서 PK에 맞선 보존량·정밀도 곡선은 확인되지 않았다."
- date: "2026-12-13"
  query: "GateSight KV eviction github release GDN hybrid code before:2026-12-14"
  where: "Web 및 공개 저장소"
  found: ["arXiv:2610.14754v2"]
  conclusion: "GateSight의 공식 실행 구현은 확인하지 못했다. 시험하는 퇴출 규칙에 한정한 결론은 가능하다."
- date: "2026-12-13"
  query: "Random Attention official release; SealKV vLLM plugin deployment support"
  where: "GitHub 공식 저장소 및 플러그인 README"
  found: ["github:SalesforceAIResearch/Random-Attention", "github:Dao-AILab/sealkv-kv-quant-inference"]
  conclusion: "두 공개 구현이 존재한다. SealKV 플러그인 문서는 vLLM 0.16.0을 대상으로 한다. 현재 하이브리드 실행 경로와 동일 피크에서의 적격성은 별도 검증이 필요하다."
refs:
- id: "github:SalesforceAIResearch/Random-Attention"
  title: "Random Attention: Rethinking KV Cache Eviction for Efficient Reasoning"
  url: "https://github.com/SalesforceAIResearch/Random-Attention"
  verified: true
  checked_at: "2026-12-13"
- id: "github:Dao-AILab/sealkv-kv-quant-inference"
  title: "SealKV vLLM plugin"
  url: "https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/main/sealkv_vllm/README.md"
  verified: true
  checked_at: "2026-12-13"
papers: []
```