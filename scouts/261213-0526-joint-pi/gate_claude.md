# 가치 게이트 결과: 261213-0526-joint-pi

두 후보 모두 REJECT입니다. 둘 다 저자에게 수정 요청으로 돌려보냅니다.

## K1: 상태를 FP32로 바꾼 뒤 과거 KV를 다시 써야 하는가 (2×2 교차)

**새로운가.** 오늘(12-13) 기록된 검색을 재사용했습니다(searches.jsonl 985, 987, 1029–1034). 동일한 저비트 생성 이력에서 상태 출처와 KV 출처를 교차해 정답 종료율을 잰 연구는 없습니다. 이 점은 인정합니다.

**반대 근거:**
1. **어떤 결과도 배포 결정을 바꾸지 못합니다 (`cannot-fail`, `peripheral`).**
   - CHARTER §1(줄 32)은 메모리 단위를 (batch, seqlen)의 최고 사용량으로 정합니다. 그런데 후보가 직접 계산했듯이 16K 시퀀스의 최고 사용량에는 처음부터 KV3+FP32를 쓰는 셀도 들어갑니다(Q 경로 8K 56.68 MiB, 16K 분기 144 MiB).
   - 후보도 "조기 상태 압축의 경제적 이득은 입증되지 않았다"고 씁니다.
   - E-0100은 4K 이상 모든 구간에서 KV를 압축하는 쪽이 같은 바이트당 더 쌉니다(8–16K에서 d = +1.64, "상태는 FP32로 두고 KV를 압축"). E-0108 ZebraLogic도 KV3+FP32 > K3S5입니다.
   - 따라서 WIN이든 KILL이든 실천은 같습니다. 처음부터 FP32 상태로 시작하므로 상태 전환이 일어나지 않습니다. WIN이면 바뀐다는 "공동 배분 탐색에 KV 재작성 비용을 넣는다"는 운영 중인 방법이 아닙니다.
2. **이해 질문으로서도 가치가 크지 않습니다.**
   - 원인 질문이고 모든 답이 방법을 그대로 두므로 등급은 최대 moderate입니다.
   - 배분에 필요한 것은 KV×상태 상호작용 면 자체이고, 이는 E-0108 그리드가 이미 직접 잽니다.
   - 2611.38968 §7.1은 두 오차가 "약하게만 초가산적이어서 거의 독립적으로 배분할 수 있다"고 보고합니다(상호작용은 작은 모델에서 약 3%, 9B에서는 0).
   - 내부 선행 결과 E-0082는 같은 4B, 실제 GGA@44 폭에서 "KV로 제거 가능한 꼬리가 24개 층 모두에서 약 0"이었습니다. E-0071 기록상 teacher-forced dNLL은 상한 도달률 순위를 잘 맞춥니다(ρ .77–.93). 이 결과 하나로 기각하지는 않지만, 남은 질문을 좁힙니다.
3. **정밀도.** 후보는 불일치율 0.25를 가정했습니다. 하지만 분기 뒤 같은 난수열을 써도 토큰이 갈라지면 사실상 독립 표본이 됩니다. 정확도 약 0.5인 적격 문항에서는 불일치율이 0.4–0.5에 가깝습니다(2p(1−p)이고, 문항 난이도 상관만큼 낮아짐).
   - 불일치율 0.4이면 n=800에서 반폭이 5.0%p입니다. WIN에는 점추정이 10%p 이상이어야 하고, 이는 E-0108 격차의 약 1/3이 과거 KV에 실려 있다는 뜻입니다.
   - 적격률(8K에서 아직 추론 중인 비율 16% 이상)은 측정되지 않았습니다.

**수정 요청.** 조기 상태 압축이 실제로 이득인 체제를 먼저 측정해야 합니다(예: 연속 배칭에서 같은 실측 최고 사용량으로 받을 수 있는 시퀀스 수). 그 뒤 질문을 방법 비교로 바꿔야 합니다. 상태 전환(KV 재작성 유무) 대 처음부터 KV3+FP32, 그리고 PM-KVQ+FP32를 같은 실측 최고 사용량과 처리량에서 비교하고, 2×2는 부차 판독으로 둡니다. D-008("분해 분석 금지")과 2×2 귀속 설계가 충돌하지 않는지도 밝혀야 합니다.

## K2: 생성 길이 기반 층별 KV 비트 × 상태 코덱 공동 탐색

**가장 가까운 공개 결과.** 2611.38968 §7.2에서 4B는 "layer 0 costs +0.394 nats alone, 80% of the summed single-layer effects"입니다. 측정은 RTN 4비트, P+D = 512 토큰입니다. 저자들은 "We leave a mixed-precision scheme to future work"라고 씁니다. 2610.15139 / NeurIPS 173810은 학습된 층별 배분이 첫 층 보호로 수렴하고, 32K에서 상태를 버리는 것보다 낫지 않다고 보고합니다.

**반대 근거:**
1. **Stage A의 WIN을 경쟁 설명도 그대로 예측합니다.** "6개 그룹 중 2개 이하가 격차의 60% 이상"이라는 결과는 짧은 문맥 설명(2611.38968의 층 0 집중)이 이미 예측합니다. 그래서 집중이 나와도 "긴 생성의 민감도는 짧은 문맥과 다르다"는 논지를 지지하지 못합니다. 결정적인 것은 집중 여부가 아니라, 긴 생성 순위가 GGA의 기울기 순위나 층 0 순위와 다른지입니다. 게다가 GGA는 이미 앞쪽 층에 7비트를 주고, E-0082에서 GGA 위에 층 0 보호를 더하면 NLL이 +.0036 [.0013, .0058] 악화됐습니다.
2. **Stage A는 판정할 수 없습니다.**
   - 120문항에서 그룹 효과 하나의 짝지은 SE는 약 √(0.25/120) = 0.046입니다.
   - 총 격차 0.25 기준으로 그룹당 효과는 집중 가설이면 약 0.075, 분산 가설이면 약 0.042입니다. 차이 0.033은 1 SE보다 작고, "1.5배 이내" KILL도 구간 ±0.09로는 판정되지 않습니다.
   - 0.033을 2 SE로 가르려면 8–16K 문항이 팔당 약 980개 필요하고, 팔은 12개입니다.
   - 한 번에 하나씩 보는 민감도는 가산성을 가정하므로 D-008과도 충돌합니다.
3. **Stage B는 기존 구성 중에서 고르는 일입니다.** 코덱 {fp32, GGA@4/5/6} × KIVI {2,3,4} 안에서 NSGA2 탐색을 하는 것이고, PROMPT는 이를 incremental로 봅니다. 차원은 다르지만 CHARTER의 2단계 기록에서 200배치 중 162배치가 어떤 예산도 개선하지 못했습니다.
4. **보정 데이터.** ZebraLogic과 MATH 문항을 보정에 쓰는 것은 D-005("보정·선택에 벤치마크 데이터 금지")에 걸립니다.
5. **표본 수가 패킷에 없습니다.** 시험 문항 중 8–16K 구간 문항 수가 없어 Stage B 정밀도를 계산할 수 없습니다(`missing in packet`).

**수정 요청.** 결정적 대조를 "긴 생성으로 보정한 층별 배분, 단 GGA 계획과 다른 것" 대 GGA@B+PW(E-0109 예산)로 두고, 같은 바이트의 보류 문항 8–16K 구간에서 비교해야 합니다. 보정 데이터는 벤치마크 밖에서 가져와야 합니다. 구간별 문항 수와 짝지은 불일치율은 E-0108 행에서 계산합니다. 짧은 문맥 설명(층 0 / GGA)과 다른 예측을 하나 명시해야 합니다.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "cannot-fail; peripheral", parent: "", missing: "", searched: "2026-12-13 reused: searches.jsonl 985 'hybrid GDN KV error written into recurrent state transplant', 987 'quantized reasoning trace continued by full-precision re-prefill', 1029-1034 '...state-only vs KV repair; cache repair re-prefill KV recompute after:2026-11-01'", nearest: "arXiv:2611.38968 §7.1 'two errors only weakly super-additive... memories can be allocated almost independently' (interaction ~3%, 0 at 9B); arXiv:2611.09709 Tab.23 (KV swap recovers 91.5% under approximate prefill); E-0082 done: 'at GGA@44's widths the KV-removable tail is ~0 in all 24 layers'; E-0070 hold (single-shot 4-bit layer-0: KV carries .80/.68); E-0100 hold: KV cheaper per byte than state at every bin >=4K", shown: "with GGA's actual widths the historical-KV-removable NLL tail is ~0 (E-0082); KV and state errors are near-additive (2611.38968); deployment keeps the state fp32 from the start (E-0100, E-0108)", open: "whether past KV written under GGA+PW state carries >=5pp of termination loss after an fp32 switch (no paper crosses them on the same history)", reason: "Under the charter's (batch, seqlen) peak, the packet's own arithmetic shows KV3+fp32 from step 0 fits the same 16K peak and 'early state compression has no proven economic gain'; E-0100 says compress KV, keep fp32 state. A mid-run state switch is not a live practice, so WIN and KILL both lead to 'fp32 state from the start'. The allocation-relevant interaction is measured directly by the E-0108 grid. Precision: once branches diverge, sampled continuations are near-independent; at discordance 0.4 and n=800 the half-width is 5.0pp, so WIN needs a point estimate >=10pp (~1/3 of the whole E-0108 state gap) against E-0082's ~0 prior; the eligible rate (>=16%) is unmeasured", contribution: "If WIN: KV written under a low-bit recurrent state stays damaged after the state is restored, so state/KV errors are not separable along the history. This applies only to a deployment that switches state precision mid-run, which no evidence supports.", repair: "first measure a regime where early state compression pays (continuous batching: admitted sequences at matched measured peak vs KV3+fp32 from start); then turn it into a method contest: state switch (+/- KV rewrite) vs KV3+fp32 from start vs PM-KVQ+fp32 at matched measured peak and throughput, with the 2x2 as a secondary read; reconcile with D-008", accept_if: ""}
- {id: "K2", verdict: REJECT, class: incremental, pattern: "knob; strawman-rival", parent: "", missing: "", searched: "2026-12-13 web(extended): 'per-layer mixed precision recurrent state and KV cache joint bit allocation hybrid Gated DeltaNet long generation reasoning 2026'; read arXiv:2611.38968 html §7.1-7.2; map.jsonl 97/130/319 (2610.15139 / NeurIPS173810)", nearest: "arXiv:2611.38968 §7.2: 4B 'layer 0 costs +0.394 nats alone, 80% of the summed single-layer effects' (RTN4, P+D=512), 'We leave a mixed-precision scheme to future work'; arXiv:2610.15139: learned per-layer allocation collapses to protecting first layers, no better than discarding state at 32K; E-0082 done: layer-0 protection over GGA +.0036 [.0013,.0058] NLL; G-0165 (GGA gradient weighting stays); E-0108/E-0109 running (uniform cells, GGA@5/6)", shown: "per-layer state sensitivity on 4B is concentrated in layer 0 at short context; GGA already gives early layers ~7 bits; extra early-layer protection over GGA hurts NLL", open: "whether an allocation ranked by 8-16K generation sensitivity differs from GGA's gradient plan and beats GGA@B+PW at equal bytes on held-out 8-16K items", reason: "Stage A WIN ('<=2 of 6 groups carry >=60%') is predicted by the short-context rival (2611.38968 §7.2), so it cannot support the thesis. Stage A is undecidable: paired SE per group effect ~sqrt(.25/120)=.046 vs a concentrated-minus-diffuse difference of ~.033; the 1.5x KILL needs ~980 items per arm x 12 arms. One-at-a-time sensitivity assumes additivity (D-008). Stage B is selection among existing codecs (NSGA2 over {fp32,GGA@4/5/6} x KIVI{2,3,4}); calibrating on MATH/ZebraLogic items breaks D-005. The 8-16K test-item count is missing in packet.", contribution: "If it wins: GGA's short-context gradient plan misallocates state bits for long generation, and the fix is a per-layer fp32/GGA mix. As written the contribution is a tuned configuration over existing codecs.", repair: "make the decisive contrast 'long-generation-ranked allocation that differs from GGA's plan' vs GGA@B+PW (E-0109 budgets) at equal codec bytes on held-out 8-16K items; state the prediction where long-gen ranking departs from layer-0/GGA ranking; calibrate on non-benchmark long generations (D-005); compute bin counts and paired discordance from E-0108 rows; drop Stage A as a gate", accept_if: ""}
```

```searches
searches:
- {query: "per-layer mixed precision recurrent state and KV cache joint bit allocation hybrid Gated DeltaNet long generation reasoning 2026", where: "web (extended)", purpose: "K2 novelty: joint per-layer KV x state allocation for long generation", found: ["arXiv:2611.38968", "arXiv:2608.27513", "arXiv:2609.38169", "arXiv:2609.30950"], conclusion: "No joint per-layer KV x state mixed-precision allocation for long generation found. 2611.38968 §7.2 shows 4B per-layer state sensitivity concentrated in layer 0 (80% of summed single-layer effects, 512 tokens) and leaves mixed precision to future work.", date: "2026-12-13"}
refs:
- {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968", verified: true, checked_at: "2026-12-13"}
- {id: "arXiv:2608.27513", title: "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization", url: "https://arxiv.org/pdf/2608.27513", verified: false, checked_at: "2026-12-13"}
- {id: "arXiv:2609.30950", title: "Low-Bit Recurrent States in Hybrid Language Models", url: "https://arxiv.org/pdf/2609.30950", verified: false, checked_at: "2026-12-13"}
papers:
- {id: "arXiv:2611.38968", passage: "§7.2 4B: 'layer 0 costs +0.394 nats alone, 80% of the summed single-layer effects'; 'We leave a mixed-precision scheme to future work'; §7.1 'the two memories can be allocated almost independently'", used_for: "K2 nearest, K1 rival"}
```

Sources:
- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs (arXiv:2611.38968)](https://arxiv.org/html/2611.38968)
- [hybridquant code](https://github.com/skytinstone/hybridquant)
- [DAMP (arXiv:2608.27513)](https://arxiv.org/pdf/2608.27513)
- [STEPQuant (arXiv:2609.38169)](https://arxiv.org/pdf/2609.38169)
- [Low-Bit Recurrent States in Hybrid Language Models (arXiv:2609.30950)](https://arxiv.org/pdf/2609.30950)
- [AMOR (arXiv:2602.13215)](https://arxiv.org/pdf/2602.13215)
