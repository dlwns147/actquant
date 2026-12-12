# 가치 게이트: 배치 261213-0617-dynalloc (K1, K2)

두 후보 모두 채택하지 않습니다. K1은 질문 자체는 가치가 있지만 결정적인 경쟁 대조군이 빠져 있어 REJECT하고 보완을 요청합니다. K2는 사전 등록한 WIN 기준을 계산상 달성할 수 없어 REJECT합니다.

## K1: 실행 상태를 처음엔 fp32로 두고, KV가 예산을 채우는 시점에 한 번만 압축하는 정책

**전제를 기록으로 반증할 수 있는지 확인했습니다.**
- 부족분은 기록에 있습니다.
  - E-0100에서 실행 상태 압축은 4K를 넘는 모든 구간에서 KV 압축보다 같은 바이트당 손실이 큽니다. GGA@44 상태 arm은 .350이고 cap 비율은 63.5%입니다.
  - E-0108에서 8-16K 구간의 정답률은 K3S5 .66, KV4+fp32 .85입니다.
- 이미 이 공백을 메우는 기존 방법은 기록에서 찾지 못했습니다.
  - 오늘 같은 배치의 검색 1018, 1043, 1047, 1048은 "실행 중 상태 정밀도 전환"이 공개된 적이 없다고 결론냈습니다.
  - StateTier(map:134)의 open 항목도 "생성 도중 정밀도 전환"입니다.
  - 그래서 새 웹 검색은 LoReS 원문 확인 한 건만 했습니다.

**K1에 불리한 가장 강한 논거는 빠진 경쟁 설명입니다.**
- 상태 압축의 손상이 노출 시간 때문이 아니라 결정적 반올림의 편향 때문일 수 있습니다.
- 그 근거는 세 가지입니다.
  - E-0100에서 bf16 실행 상태(Sb)조차 .542로 무너졌습니다. 25 MB나 쓰는데도 그렇습니다.
  - Lost in Rounding은 같은 폭에서 반올림 방식만 SR로 바꿔 수학 정답률을 70.8%에서 85.6%로 회복했습니다(frontier).
  - LoReS 초록은 SR을 쓴 "robust 8-bit state quantization"을 주장합니다.
- 8비트 SR 상태는 약 12.2 MiB로, S5(8.7 MiB)보다 3.5 MiB만 더 듭니다. KV3로 치면 약 400토큰분입니다.
- 이 설명이 맞으면 정적 K3+8비트 SR 셀이 K3S5와 거의 같은 길이까지 가면서 KV3+fp32에 가까운 정답률을 냅니다.
- 이때 생기는 문제는 이렇습니다. K1의 WIN은 대조군 A(정적 셀 중 S5와 fp32만 비교)와 B(PM-KVQ+S5)만 이기면 성립합니다. 그런데 실제로 배포될 처방은 정적 8비트 SR이 됩니다.
- 따라서 WIN이 났어도 이 경쟁 설명 아래에서는 결정을 바꾸지 못합니다. 이는 비교 대조군이 빠진 설계 결함이고, 규칙상 PARK가 아니라 REJECT와 보완 요청입니다.

**A 대조군과의 비교는 구조상 질 수 없습니다.**
- 전환 전까지 이 정책은 KV3+fp32와 토큰 단위로 같습니다. 전환 후에는 K3S5와 같은 길이 용량을 가집니다.
- 그래서 문항마다 두 정적 셀 중 나은 쪽을 거의 따라갑니다. 저자도 이 점을 인정하고 B 조건을 붙였는데, 그 판단이 맞습니다.
- 결정적 비교는 B와의 비교, 즉 "처음 L_switch 토큰 동안 fp32로 버티면 긴 문항의 압축 상태 손상이 줄어드는가"입니다.

**정밀도는 판정이 가능한 수준입니다.** 저자의 계산보다 낫습니다.
- B와의 차이는 모든 문항에서 생깁니다. 다만 짧은 문항은 E-0100 <4K 결과상 상태 압축의 차이가 거의 없어 불일치가 적습니다.
- 약 800문항, 불일치 q≈.1을 가정하면 paired SE는 약 .011입니다.
- 예상 효과는 적격 비율 .3 × 회복 비율 .5 × 간극 .19로 약 .03입니다. 따라서 정밀도는 거절 사유가 아닙니다.

**분류와 기여.** class는 moderate입니다.
- 이기면 "하이브리드 상태 dtype을 배포 상수가 아닌, 요청별·시간별 배분 변수로 다뤄야 한다"는 결론이 나옵니다. 지면 그 선택지가 이 범위에서 폐기됩니다.
- 둘 다 알 가치가 있습니다. 다만 PM-KVQ의 progressive 발상을 상태 쪽에 옮긴 것이라 strong은 아닙니다.

## K2: KV가 늘어날 때 GDN 상태의 value 방향별로 정밀도를 점진적으로 낮추는 정책

**제시한 수학적 근거는 새 예측을 만들지 않습니다.**
- 식 S'U = A_t(SU) + β k (vᵀU)는 A_t가 key 축에만 작용한다는 사실을 다시 쓴 것입니다.
- 따라서 표준 기저를 포함한 어떤 직교 value 기저에서도 value 열은 서로 독립적으로 갱신됩니다. 이는 채널별 양자화가 이미 이용하는 성질입니다.
- 방향별 혼합 정밀도 자체는 이미 있습니다. LoReS는 감쇠 기준의 채널별 혼합 정밀도를, Plane은 공유 기저를 씁니다.
- 새로운 점은 "시간에 따라 바뀐다"는 것뿐인데, 이는 K1의 질문을 더 잘게 쪼갠 변형입니다(split).

**+6%p WIN은 계산상 달성할 수 없습니다.** 가정은 두 가지입니다. 손상은 압축 상태로 보낸 시간에 따라 단조 증가하고, 단일 전환의 손상은 처음부터 압축한 경우 이하입니다.
1. 126 MiB 예산에서 단일 전환 대조군은 약 11.8K토큰까지 fp32를 유지합니다. 이는 K2 자신의 계산입니다. 방향별 정책과 단일 전환은 11.8K 이후의 꼬리 구간에서만 다릅니다.
2. 그 꼬리 구간에서도 방향별 정책이 fp32로 남기는 방향은 12.3K에서 119개, 16.9K에서 약 8개로 줄어듭니다. 끝으로 갈수록 단일 전환과 같아집니다.
3. 따라서 방향별 정책이 단일 전환보다 얻을 수 있는 이득의 상한은 다음 곱으로 제한됩니다.
   - 11.3K 이상 출력하는 문항의 비율(약 15%로 추정. E-0108에서 6K를 넘는 문항이 25-35%이므로)
   - × 처음부터 압축한 경우의 전체 간극 .19(E-0108 8-16K 구간, K3S5와 KV4+fp32의 차이)
   - ≈ 2.9%p
4. 이 상한은 방향별 정책이 간극 전체를 회복한다고 가정한 값입니다. 그래도 6%p에 못 미칩니다.
5. 대조군을 FP8+SR로 두면 간극은 더 작아집니다. ReplaySSM은 FP8+SR이 fp32와 잡음 범위 안이라고 보고합니다.

**결론.** intersection-union 방식으로 대조군 8개를 모두 이겨야 하므로 WIN은 일어나지 않습니다. 예상 결과는 KILL 조건(단측 95% 상한 < 6%p)입니다. 그러니 이 실험을 돌려도 새로 결정되는 것이 없습니다. class는 incremental입니다.

```gate
gate:
- {id: "K1", verdict: REJECT, class: moderate, pattern: "strawman-rival", parent: "", missing: "", searched: "2026-12-13 재사용: searches 1018 'GDN delayed state quantization active state switch', 1043 'mid-generation switching recurrent state...', 1047 'dynamic recurrent state precision during decoding', 1048 'StateTier/SinkState/LeapQuant', 1053 LoReS abstract; 2026-12-13 web: arxiv.org/abs/2611.01864 재확인", nearest: "arXiv:2611.01864 LoReS abstract: 'robust 8-bit state quantization ... stochastic rounding ... limit error accumulation under repeated requantization', precision는 decay 기준 head/channel별이며 시간 전환 없음; arXiv:2612.07603 StateTier (실행 상태 항상 fp32, open=생성 중 전환); arXiv:2611.12127 Lost in Rounding (같은 폭에서 SR로 70.8->85.6%); 내부 E-0100 hold (Sb bf16 .542, S .350, cap 63.5%), E-0108 running (8-16K K3S5 .66 vs KV4+fp32 .85), E-0078 done (progressive KV4->2 +10.8pp)", shown: "실행 중 상태 정밀도 전환은 공개된 바 없음; 상태 압축이 KV보다 바이트당 비쌈(E-0100); 결정적 반올림은 bf16에서도 붕괴를 일으키고 SR이 이를 회복(Lost in Rounding); LoReS는 SR 8비트를 robust하다고 주장", open: "B와의 비교(fp32 선행 구간이 긴 문항의 압축 상태 손상을 줄이는가)는 열려 있음. 단 정적 KV3+8비트 SR 상태(+3.5 MiB) 대비 이기는지는 아무도 검증하지 않음", reason: "편향-반올림 경쟁 설명 아래에서는 정적 K3+8비트 SR 셀이 K3S5 수준의 길이 용량(약 0.4K 토큰 차이)과 fp32에 가까운 정답률을 동시에 가질 수 있음. 이 경우 일정 정책이 A(S5/fp32만)와 B(PM-KVQ+S5)를 모두 이겨 WIN이 나도 배포 처방은 정적 8비트 SR이 됨. 따라서 WIN이 D1의 선택을 바꾸지 못함. A와의 비교는 구조상 질 수 없음(전환 전 KV3+fp32와 토큰 동일, 전환 후 K3S5 용량). 정밀도는 문제 아님(약 800문항, q≈.1 → paired SE≈.011, 예상 효과≈.03)", contribution: "하이브리드 서빙에서 같은 시퀀스별 피크라면, 실행 상태를 KV가 예산을 채울 때까지 fp32로 두고 한 번만 압축하는 것이 가장 강한 정적 상태 codec과 PM-KVQ식 progressive KV보다 긴 추론 정답률이 높음. 즉 상태 dtype은 시간에 따라 바뀌는 요청별 배분 변수여야 함", repair: "정적 KV3 + 8비트 SR 실행 상태 arm(LoReS 또는 ReplaySSM recipe, 같은 vLLM fake-quant 경로)을 incumbent에 추가하고, WIN이 그 arm 대비 하한 >0을 요구하게 할 것. 일정 정책의 전환 목표도 {S5, 8비트 SR} 중 사전에 고정할 것. 8비트 SR이 8-16K 구간에서 fp32와 동률이면 이 질문은 폐기, 아니면 그대로 진행", accept_if: ""}
- {id: "K2", verdict: REJECT, class: incremental, pattern: "split", parent: "K1 (같은 배치 후보, 등록 parent 아님)", missing: "", searched: "2026-12-13 재사용: searches 1045 'GDN mixed precision value orthogonal rotation...', 1044 CarryKernel/Plane, 1042 ReplaySSM FP8+SR, 1043, 1047", nearest: "arXiv:2612.02307 Plane §3 (공유 value 기저 + 적응 잔차); arXiv:2611.01864 LoReS (decay 기준 head/channel별 혼합 정밀도 + SR); arXiv:2610.13778 ReplaySSM §7.4 (공용 FP8+SR이 FP32의 잡음 범위 안); 내부 E-0108 8-16K 간극 .19", shown: "value 방향(채널)별 정밀도 차등과 고정 기저는 이미 있음. value 열의 독립 갱신은 A_t가 key 축에만 작용한다는 사실에서 자명함(모든 직교 기저에서 성립)", open: "없음. 남는 새 요소는 시간에 따른 전환이며, 이는 K1의 질문을 방향 단위로 쪼갠 것", reason: "도출(가정: 손상은 압축 노출 시간에 대해 단조, 단일 전환 손상 ≤ 처음부터 압축한 손상): 126 MiB에서 단일 전환 대조군은 약 11.8K까지 fp32를 유지하므로 두 정책은 그 이후 꼬리에서만 다르고, 방향별 정책의 fp32 방향도 12.3K 119개 → 16.9K 8개로 줄어듦. 단일 전환 대비 이득 상한 ≈ (출력 11.3K 초과 문항 약 15%) × (전체 간극 .19) ≈ 2.9%p < 사전 등록한 6%p. FP8+SR 대조군 대비로는 더 작음. 따라서 IUT WIN은 일어날 수 없고 예상 결과는 KILL이며, 실행해도 결정이 바뀌지 않음", contribution: "(위원 작성) KV 증가에 맞춰 GDN 상태의 value 방향별로 fp32를 점진 해제하면 단일 전환보다 낫다. 이는 K1의 전환 시점 질문을 세분화한 변형으로 incremental임", repair: "독립 후보로는 진행하지 말 것. K1(보완 후)에서 전환 이후 꼬리 구간의 fp32 가치가 측정 가능하게 나타날 때만, 그 결과의 상한(꼬리 비율 × 회복분)으로 margin을 다시 세워 K1의 arm으로 제안할 것", accept_if: ""}
```

```searches
searches:
- {query: "arXiv 2611.01864 abstract re-read (LoReS): bit-widths, SR, models, time-varying precision", where: "arxiv.org/abs/2611.01864", found: ["arXiv:2611.01864"], conclusion: "8-bit state robust with SR against repeated requantization; Qwen3.5-9B, Nemotron-H-8B, Kimi-Linear-48B; no reasoning accuracy vs fp32 in the abstract; mixed precision by decay (heads/channels), not over decode time", date: "2026-12-13", batch: "scouts/261213-0617-dynalloc", by: "claude-gate"}
refs: []
papers: []
```
