```first_pass
first_pass:
- {question: "Qwen3.5-4B를 메모리 상한 아래에서 긴 출력으로 돌릴 때, 순환 상태 1 MB가 KV 1 MB보다 정답률에 더 크게 기여한다(8-16K 구간에서 MB당 +1.64점). 이 차이가 상태를 매 스텝 round-to-nearest로 다시 양자화할 때 쌓이는 반올림 편향 때문이라면, 바이트를 더 쓰지 않는 확률적 반올림(SR)이나 결정적 dither로 없앨 수 있다. 그렇다면 상한별 KV/상태 바이트 배분(공동 탐색의 핵심 입력)을 KV 쪽으로 옮겨야 한다. 해상도(비트 수) 부족 때문이라면 지금처럼 비트를 통화로 쓰는 배분(GGA류)이 맞다. 행동을 가르는 최소 차이는 같은 바이트에서 8-16K 구간 정답률 +0.05 이상이거나, 8-16K의 MB당 상태 가치가 절반 이하로 줄어드는 것이다.", source: "논문 간 불일치. arXiv:2611.12127 Lost in Rounding: bf16 상태를 RTN으로 반올림하면 Qwen3.5-9B의 cap hit가 118에서 223으로 늘고 정답률이 85.6%에서 70.8%로 떨어진다. 같은 폭의 SR이나 integer-hash SR을 쓰면 FP32 수준으로 돌아온다(cap hit 113, 85.6%). 저자 결론은 '해상도 부족이 아니라 대부분 반올림 편향'이다. arXiv:2609.39185는 RTN이 짧은 평가에서는 가장 좋아 보이지만 긴 생성에서는 작은 갱신을 버려 뒤처진다고 보고하고, Weyl dither가 SR보다 낫다고 한다. 반대쪽 arXiv:2611.38968 §7.3에서는 4비트 상태에 SR을 쓰면 0.8B의 teacher-forced loss가 +5.248 nats로 가장 나빴고, error feedback(16비트 잔차, 4B 요청당 약 25 MB)이 필요했다. arXiv:2610.15139도 SR은 해법이 아니라고 본다. 4-6비트 상태에서 생성 정답률과 cap hit로 RTN과 SR/dither를 비교한 연구는 없다. GGA(arXiv:2610.39931)는 반올림 방식을 밝히지 않았고, §6은 반복과 과잉 길이의 원인을 미해결로 남겼다. 우리 쪽 근거는 areas.md다. E-0100의 MB당 상태 가치(8-16K +1.64), E-0111 LS(.607)와 K3S5(.527)에서 생긴 손실이 대부분 16K 한도에서 끝나지 못한 생성이라는 점이 해당한다.", rival: "해상도 설명(arXiv:2611.38968, 2610.15139, frontier hybrid 1행과 2행): 저비트 상태의 손상은 비트 수와 잔차 보존으로만 줄어들고 SR은 오차를 키운다. 이 설명대로라면 같은 바이트에서 SR/dither는 cap hit와 오답을 늘리거나 바꾸지 못하고, 상태의 MB당 가치도 그대로다. 편향 설명(arXiv:2611.12127, 2609.39185)대로라면 SR/dither는 반복 루프와 cap hit를 줄이고, 8-16K 구간에서 상태 바이트의 한계 가치가 KV 쪽으로 내려온다.", test: "frontier hybrid 2행(GGA+PW)과 1행(joint, error feedback), 그리고 dense 5행(PM-KVQ 방식 progressive KV인 PK)에 맞서는 비교다. 단위는 E-0111의 MATH 1,086문항, 상한 144.83 MB, 출력 한도 16,384다. 개입: LS와 K3S5에서 상태 코덱(GGA+PW, PW FP8 큐 포함)의 반올림 규칙만 RTN, SR(integer-hash), Weyl dither로 바꾸고 바이트는 똑같이 둔다. 우리 GGA 구현이 RTN인지는 2단계에서 먼저 확인한다. 측정: A0 길이 구간별(<8K, 8-12K, 12-16K) 정답률, cap hit 비율, 끝나지 못한 생성 중 정확 반복 루프의 비율. 그다음 E-0100 설계로 8-16K의 MB당 상태 가치를 dither 상태에서 다시 측정한다. 승리 규칙: 같은 메모리에서 LS-dither가 PK(.603)를 짝지은 비교로 이기면, 공동 탐색은 반올림 규칙을 비용 없는 차원으로 넣고 상한별 바이트를 KV로 재배분한다. 차이가 없거나 나빠지면 해상도 설명이 남고, 비트 통화 배분(GGA류)을 공동 탐색의 상태 항으로 유지한다. 주의: PK는 fp32 상태이므로 PK의 손상은 이 개입으로 설명되지 않는다. 결과는 LS와 K3S5 쪽 배분에 대한 판정이다."}
- {question: "하이브리드(GDN 24층 + 어텐션 8층)에서 메모리 상한이 빠듯할 때 KV를 '많은 토큰 × 낮은 비트'로 둘지 '적은 토큰(축출) × 높은 비트'로 둘지의 선택이 순환 상태 정밀도에 따라 뒤집히는지 묻는다. 뒤집힌다면 공동 탐색은 보존/정밀도와 상태 비트를 함께 골라야 하고, BreadthKV의 dense 규칙('breadth가 이긴다')을 하이브리드에 그대로 쓰면 안 된다. 행동을 가르는 최소 차이는 상태를 fp32에서 GGA로 바꿨을 때 축출+3비트 대 breadth 2비트 순위가 뒤집히거나, 그 격차가 0.05 이상 변하는 것이다.", source: "arXiv:2610.05685 BreadthKV(dense)와 우리 E-0113/E-0115(하이브리드) 결과의 충돌(literature.md contradicts 항목). BreadthKV에서는 저비트로 토큰을 더 남기는 쪽이 18개 설정 중 17개에서 축출을 이겼고, 축출하면 표본의 91%가 길이 한도에 닿았다. 우리 하이브리드에서는 3비트로 적게 남긴 쪽이 2비트로 많이 남긴 쪽보다 나았다. arXiv:2611.07605는 'native recurrent state가 버린 사실을 이미 담고 있을 수 있다'는 점을 dense로는 측정할 수 없다고 열어 두었다. GateSight(arXiv:2610.14754)는 GDN 신호가 미래 KV 유용성을 예측한다고 보고하지만, 상태를 fp로 두었고 상태 정밀도와 보존을 같은 바이트 상한으로 가격 매기지 않았다.", rival: "BreadthKV의 coverage 손실 설명: 축출은 상태 정밀도와 무관하게 이탈과 cap hit를 낳는다. 따라서 하이브리드에서 breadth가 진 이유는 2비트 KIVI 자체의 정밀도 바닥 때문이고, 상태를 낮춰도 순위는 그대로여야 한다. 상태 운반 설명: GDN 상태가 축출된 생성 내용을 운반하므로 축출이 싸다. 이 설명대로라면 상태를 GGA 5.78비트로 낮출 때 축출 쪽 손상만 커지고 순위가 좁혀지거나 뒤집힌다.", test: "frontier dense 5행/2행 계열과 areas 3번(BreadthKV, 상한별 폭 보정)에 맞서는 비교다. 단위는 MATH 긴 출력, 상한 144.83 MB, 16K다. 2×2 설계: {BreadthKV를 하이브리드에서 공개 레시피대로 상한별 b로 보정한 breadth, 축출+KV3(BreadthKV와 같은 보존 점수)} × {fp32 상태, GGA+PW 상태}. 상태 바이트 차이는 같은 상한 안에서 KV 토큰 수로 흡수한다. 측정: 구간별 정답률, cap hit, 축출된 생성 구간을 다시 참조하는 문항의 오답률. 결과별 선택: 순위가 상태 정밀도에 따라 바뀌면 공동 탐색에 보존 차원을 상태 비트와 함께 넣는다. 바뀌지 않으면 KV 보존/정밀도는 상태와 따로 고르고 하이브리드 규칙은 '정밀도 우선'으로 고정한다. 먼저 BreadthKV의 dense 수치(Qwen3-8B AIME25 B=512, 41.2)를 공개 코드로 오차 범위 안에서 재현해 기준 레시피가 충실한지 확인해야 한다."}
leads:
- arXiv:2606.00206의 과잉사고 설명: 양자화 잡음이 고엔트로피 위치의 'wait/but' 토큰을 바꾸고(ρ=.92), 분기가 늘어 생성이 끝나지 않는다. 우리 PK(fp32 상태)와 LS가 같은 문항에서 실패해 문항별 oracle 이득이 0인 현상을 설명할 수 있다. 다만 이것은 디코딩 쪽 개입이라 배분 범위 밖이다.
- arXiv:2609.30950의 observability-Gramian 상태 비트 배분: 보정 데이터 없이 6비트에서 FP32 대비 NLL 차이가 0.005 nats 미만이다. 생성 정답률은 측정하지 않았다. GGA와 같은 바이트에서 비교할 후보다.
- arXiv:2612.03029: 공유 key 오프셋 반올림이 위치별 로짓 오차를 만들어 4비트 KV NLL이 9.12에서 2.21로 회복된다. 우리 Hadamard+KIVI g128 아래에서도 남는지가 PK 손상의 일부 원인 후보다.
```

```searches
searches:
- {query: "quantized KV cache reasoning model longer outputs fail to terminate cap hits cause repetition December 2026 arxiv", where: "web (arXiv)", hits: ["arXiv:2606.00206 Quantized Reasoning Models Think They Need to Think Longer, but They Do Not", "arXiv:2504.04823 Quantization Hurts Reasoning?", "arXiv:2606.03928 Value-Aware Stochastic KV Cache Eviction for Reasoning Models", "arXiv:2606.03458 KVarN"], open: "과잉사고 설명은 dense 가중치/활성 양자화에서 검증됐다. 하이브리드 KV+상태 압축과 메모리 상한 아래 cap hit에는 적용되지 않았다."}
- {query: "stochastic rounding recurrent state quantization long generation Gated DeltaNet 4-bit vs deterministic arxiv 2026", where: "web (arXiv)", hits: ["arXiv:2610.15139 When Dynamic Scaling Fails", "arXiv:2611.12127 Lost in Rounding", "arXiv:2609.04098 Why Gated DeltaNet Survives 4-Bit Quantization"], open: "SR의 효과를 놓고 논문 간 결론이 갈린다. 4-6비트 상태에서 생성 정답률과 cap hit로 판정한 연구는 없다."}
- {query: "online KV cache precision controller remaining memory budget decode time policy reasoning length arxiv December 2026", where: "web (arXiv)", hits: ["arXiv:2603.08727 ARKV", "arXiv:2604.04722 Don't Waste Bits!", "arXiv:2606.11164 ReasonAlloc"], open: "남은 예산과 예상 출력 길이에 맞춰 정밀도를 정하는 정책은 없다. 순환 상태 항도 없다."}
- {query: "hybrid linear attention model KV eviction generated tokens recurrent state carries evicted information long reasoning Qwen3.5 arxiv", where: "web (arXiv)", hits: ["arXiv:2610.14754 GateSight", "arXiv:2510.20787 Alleviating Forgetfulness of Linear Attention", "arXiv:2605.08301 Priming"], open: "축출된 생성 내용을 상태가 운반하는지, 그것이 상태 정밀도에 달렸는지는 시험되지 않았다."}
- {query: "low-bit recurrent state rounding bias repetition loops long reasoning hybrid model INT8 INT4 stochastic rounding generation accuracy December 2026", where: "web (arXiv)", hits: ["arXiv:2609.39185 Low-Discrepancy Dither for Quantized Recurrent State Caches", "arXiv:2609.30950 Low-Bit Recurrent States in Hybrid Language Models"], open: "dither/SR과 RTN의 순위는 NLL이나 근접도로만 비교됐다. 저비트에서 생성 정답률, cap hit, KV와의 공동 상한 비교는 없다."}
refs:
- {id: "arXiv:2611.12127", title: "Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", url: "https://arxiv.org/abs/2611.12127", checked: "2026-12-14"}
- {id: "arXiv:2606.00206", title: "Quantized Reasoning Models Think They Need to Think Longer, but They Do Not", url: "https://arxiv.org/html/2606.00206v1", checked: "2026-12-14"}
- {id: "arXiv:2610.15139", title: "When Dynamic Scaling Fails: A Scale–State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", url: "https://arxiv.org/html/2610.15139v2", checked: "2026-12-14"}
- {id: "arXiv:2609.39185", title: "Low-Discrepancy Dither for Quantized Recurrent State Caches", url: "https://arxiv.org/abs/2609.39185", checked: "2026-12-14"}
- {id: "arXiv:2609.30950", title: "Low-Bit Recurrent States in Hybrid Language Models", url: "https://arxiv.org/abs/2609.30950", checked: "2026-12-14"}
- {id: "arXiv:2610.39931", title: "GGA + pure-write window (state quantization, Qwen3.5)", url: "https://arxiv.org/html/2610.39931v1", checked: "2026-12-14"}
- {id: "arXiv:2610.14754", title: "GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs", url: "https://arxiv.org/pdf/2610.14754", checked: "2026-12-14"}
papers:
- {id: "arXiv:2611.12127", title: "Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", date: "2026-11", result: "Qwen3.5-9B, bf16 RTN 상태: cap hit 118에서 223, 정답률 85.6%에서 70.8%. bf16 SR 87.6%. integer-hash SR은 cap hit 113, 85.6%로 FP32와 같음. 6개 모델 중 5개에서 길이가 1.07-1.27배. 128K 재실행에서도 93.6 대 86.6으로 격차가 남고, 끝나지 않은 생성의 85%가 정확 반복 루프. LiveCodeBench에서 -12.6, -13.4점.", assumption: "실패는 해상도가 아니라 반올림 편향 때문이다.", endpoint: "경시 수학 590문항의 생성 정답률, cap hit, 출력 길이(32K cap).", open: "bf16만 다뤘다. INT4-8 상태와 KV 압축, 메모리 상한을 함께 건 경우는 시험하지 않았다.", contradicts: "arXiv:2611.38968 (4비트 SR 최악), arXiv:2610.15139"}
- {id: "arXiv:2606.00206", title: "Quantized Reasoning Models Think They Need to Think Longer, but They Do Not", date: "2026-05", result: "R1-Distill-Qwen-1.5B, 3비트 AWQ: MATH-500 85.6%에서 47.0%, 평균 CoT 5.2K에서 23.4K. 과잉사고 오류 19에서 139. 분포 차이는 hesitation 토큰에 몰리며 FP 엔트로피와 ρ=0.92. 마커 50개에 logit penalty를 주면 길이 12-23% 감소, 과잉사고 오류 58% 감소.", assumption: "고엔트로피 위치의 양자화 잡음이 분기 토큰 샘플링을 늘린다.", endpoint: "MATH-500 등 정답률, CoT 길이, 오류 유형. dense, 가중치(+W4A4KV4).", open: "하이브리드 상태 잡음과 KV-only 압축, 메모리 상한 아래 배분은 다루지 않았다.", contradicts: "arXiv:2504.04823 (가벼운 양자화에서는 길이 불변)"}
- {id: "arXiv:2610.15139", title: "When Dynamic Scaling Fails: A Scale–State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", date: "2026-10", result: "GDN-0.8B 토큰별 동적 INT4: 초과 NLL 5.39 nats. scale yoking 3.57. 지속 group INT4 2.05. group INT8: 2K에서 0.26, 32K에서 0.62 nats, NIAH 1.00. 학습형/knapsack 배분은 앞 3층을 보호하는 것 이상의 이득이 없음.", assumption: "상태에서 계산한 스케일이 오차를 되먹임한다.", endpoint: "NIAH 회상, teacher-forced 초과 NLL(최대 32K), Qwen3.5-0.8B/2B, Mamba-2.", open: "추론 정답률은 측정하지 않았다. yoking 뒤에 남는 손실의 원인도 미상.", contradicts: "arXiv:2611.12127 (SR에 대해)"}
- {id: "arXiv:2609.39185", title: "Low-Discrepancy Dither for Quantized Recurrent State Caches", date: "2026-09", result: "결정적 golden-ratio Weyl dither가 SR보다 일관되게 FP에 가깝다. RTN은 짧은 평가에서 가장 좋아 보이지만 긴 디코딩에서는 작은 갱신을 버려 뒤처진다(초록 기준).", assumption: "저불일치 오차가 누적 편향을 막는다.", endpoint: "FP 모델과의 근접도, 긴 디코딩 구간(세부 미확인).", open: "생성 정답률, cap hit, KV와의 공동 상한 비교.", contradicts: "arXiv:2611.38968 (SR/RTN 순위)"}
- {id: "arXiv:2609.30950", title: "Low-Bit Recurrent States in Hybrid Language Models", date: "2026-09", result: "observability Gramian 가중치로 혼합 정밀도 배분. 4비트 평균에서 초과 NLL이 최선 기준선 대비 3.3-27.9배 감소. 6비트에서 FP32와 0.005 nats 이내.", assumption: "보정 데이터 없는 해석적 왜곡 가중치로 충분하다.", endpoint: "NLL만 측정, 하이브리드 3종.", open: "생성 정답률, 출력 길이, 반올림 규칙, KV와의 공동 배분.", contradicts: ""}
```

**요약**

1. **1순위: 상태 1 MB의 높은 가치가 편향 때문인가.** 긴 출력에서 상태 바이트가 KV 바이트보다 가치가 큰 현상(8-16K에서 MB당 +1.64점)이 비트 수 부족 때문인지, 매 스텝 반올림이 쌓는 편향 때문인지 묻는다. 편향이라면 바이트 추가 없이 SR이나 dither로 없앨 수 있고, 상한별 KV/상태 배분 전체가 KV 쪽으로 움직인다.
   - 이 문제를 놓고 SR에 대한 논문 간 결론이 정면으로 갈린다. Lost in Rounding과 Weyl dither 논문은 편향 쪽, 2611.38968과 2610.15139는 해상도 쪽이다.
   - 4-6비트 상태에서 생성 정답률과 cap hit로 판정한 연구는 아직 없다.
   - PK는 fp32 상태라서 이 질문은 LS와 K3S5 쪽 배분에만 해당한다.

2. **2순위: 축출과 breadth의 선택이 상태 정밀도에 따라 뒤집히는가.** BreadthKV(dense)의 'breadth가 이긴다'는 결론과 우리 하이브리드 결과(E-0113/E-0115)가 충돌한다. 이 충돌을 상태 정밀도와 교차시켜 가른다.

Sources:
- [Lost in Rounding (arXiv:2611.12127)](https://arxiv.org/abs/2611.12127)
- [Quantized Reasoning Models Think They Need to Think Longer (arXiv:2606.00206)](https://arxiv.org/html/2606.00206v1)
- [When Dynamic Scaling Fails (arXiv:2610.15139)](https://arxiv.org/html/2610.15139v2)
- [Low-Discrepancy Dither (arXiv:2609.39185)](https://arxiv.org/abs/2609.39185)
- [Low-Bit Recurrent States in Hybrid LMs (arXiv:2609.30950)](https://arxiv.org/abs/2609.30950)
- [GGA + PW (arXiv:2610.39931)](https://arxiv.org/html/2610.39931v1)
- [Joint KV-Cache and Recurrent-State Quantization (arXiv:2611.38968)](https://arxiv.org/pdf/2611.38968)
- [GateSight (arXiv:2610.14754)](https://arxiv.org/pdf/2610.14754)
- [BreadthKV (arXiv:2610.05685)](https://arxiv.org/pdf/2610.05685)
- [Quantization Hurts Reasoning? (arXiv:2504.04823)](https://arxiv.org/pdf/2504.04823)
- [ARKV (arXiv:2603.08727)](https://arxiv.org/pdf/2603.08727)
- [ReasonAlloc (arXiv:2606.11164)](https://arxiv.org/pdf/2606.11164)
- [Don't Waste Bits! (arXiv:2604.04722)](https://arxiv.org/html/2604.04722v1)
- [Value-Aware Stochastic KV Eviction (arXiv:2606.03928)](https://arxiv.org/html/2606.03928v1)
- [KVarN (arXiv:2606.03458)](https://arxiv.org/pdf/2606.03458)
- [Why Gated DeltaNet Survives 4-Bit Quantization (arXiv:2609.04098)](https://arxiv.org/abs/2609.04098)
- [Alleviating Forgetfulness of Linear Attention (arXiv:2510.20787)](https://arxiv.org/html/2510.20787v2)
- [Priming (arXiv:2605.08301)](https://arxiv.org/html/2605.08301v1)
