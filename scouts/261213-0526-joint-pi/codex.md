```gaps
gaps:
- title: "실행 상태의 정밀도를 복구해도 과거 KV에 남은 오류가 긴 추론의 종료를 막는가?"
  root_question: "하이브리드 모델에서 저비트 반복 상태로 생성한 이력을 FP32 상태로 이어 갈 때, 과거 KV까지 다시 작성해야 16K 이내 정답 종료율을 5%p 이상 추가로 회복할 수 있는가?"
  contribution: "가설이 맞으면 반복 상태의 정밀도를 바꾸는 시점에 이미 작성된 KV도 복구 대상으로 고려해야 한다. 하이브리드 추론 엔진과 공동 정밀도 배분 연구에서 상태 전환의 가치를 평가하는 방법이 달라진다."
  source_type: "bridge (our observation x a paper's account)"
  source: |
    E-0108, observations.md 2행. Qwen3.5-4B W4에서 KV3를 고정한 ZebraLogic 정답률은 A0 출력 길이 10–13K에서 GGA+PW 60%, FP32 상태 85%, 13–16K에서는 36% 대 64%였다. 제거하면 실제 배포 후보에서 복구할 손실과 긴 생성이라는 대상의 근거가 사라진다.
    E-0070, 86행과 E-0082, 89행. 4B의 단발 4비트 상태 교란 뒤 NLL 잔차의 80%와 68%가 각각 PG-19와 FreeLaw의 과거 KV에 남았다. 반면 GGA의 실제 폭에서는 이 효과가 거의 없었고 배분 개선에도 실패했다. 전자를 제거하면 과거 KV를 개입 대상으로 선택할 근거가 약해지고, 후자를 제거하면 실제 코덱으로 반복 업데이트하는 조건에서 기존 부정 결과를 뒤집어야 한다는 요구가 사라진다.
    arXiv:2612.07603 §3, StateTier. 반복 반올림과 단발 복구 오차를 구별한다. 제거하면 현재 상태의 복구만으로 충분하다는 강한 대안의 이론적 근거가 사라진다.
    arXiv:2611.01909, Encode–Address 개입. 반복층이 현재 질의를 구성할 수 있다. 제거하면 현재 상태를 고정한 채 KV를 교체해야 하는 이유 하나가 사라진다.
    arXiv:2611.09709 표 23. Qwen3.5-9B에서 근사 prefill의 키와 값을 함께 교체하면 관련 토큰 손실의 91.5%가 회복됐다. 제거하면 동일한 반복 상태 아래에서 과거 KV를 직접 교체하는 선행 개입과 그 한계를 잃는다.
    대조할 frontier는 Hybrid #1 HybridQuant, Hybrid #2 GGA+PW, Dense #5 PM-KVQ다. 이 중 PM-KVQ는 상태 전환을 생략하고 KV에만 가용 메모리를 쓰는 실용 대안이다.
  first_pass: |
    1차의 상태·KV 동시 복방법에서 출발했다. 2차 문헌의 RidgeFill과 Who Asks, Who Answers를 검토한 결과, 동시 복구의 승리만으로는 과거 KV의 독립적인 피해를 특정할 수 없었다. 서로 다른 이력에서 가져온 상태와 KV가 맞지 않아 상태 단독 복구가 손해를 볼 수도 있다.
    이를 고치기 위해 양쪽 상태에서 KV 출처를 교차시키는 하나의 2×2 개입을 채택했다. 직접적인 인과 질문을 먼저 판정하고, 실제 재실행 스케줄의 배포 우위 주장은 보류한다. E-0082 이후 새로 생긴 근거는 E-0108의 실제 GGA+PW 장기 생성 손실과 RidgeFill의 구성요소 교체 실험이다.
  thesis: "G-31(b), D1, A1·A2. KV와 반복 상태의 공동 배분에서 과거에 사용한 상태 정밀도가 이후 KV의 가치까지 바꾸는지 규명한다."
  hypothesis: |
    동일한 토큰을 처리하더라도 저비트 상태에서 발생한 상류 표현 오차가 하류 어텐션의 KV 작성에 반복적으로 들어갈 수 있다. 상태를 FP32로 전환하면 새 반올림은 중단되지만 이미 저장된 KV 행은 유지된다.
    8K에서 아직 추론 중인 동일 문항에 대해 상태 출처가 어느 쪽이든 FP32 상태로 작성한 과거 KV를 넣으면, GGA+PW 상태로 작성한 KV에 비해 16K 이내 정답 종료율이 각각 5%p 이상 증가한다고 예측한다. 양쪽 KV의 저장 정밀도는 KV3로 동일하다.
  rival: |
    가장 강한 대안은 누적된 실행 상태 오류와 그 상태가 만드는 현재 질의가 손실의 대부분을 결정한다는 설명이다. E-0082의 부정 결과가 이를 지지한다. 이 설명을 현재 설정에 적용하면 정확한 상태를 복구한 뒤 과거 KV 출처를 바꿔 얻는 추가 회복은 5%p 미만이다. StateTier의 수축 정리는 공통 반복 입력에 대한 결과이므로 전체 하이브리드의 종료율까지 직접 예측하지는 않는다.
    반례를 구성하면 상태와 KV의 출처가 일치할 때만 성능이 높은 경우가 있다. FP32 상태+FP32 출처 KV 80%, FP32 상태+저비트 출처 KV 65%, 저비트 상태+FP32 출처 KV 55%, 저비트 상태+저비트 출처 KV 70%라고 하자. 1차 기준은 +15%p로 통과하지만 두 번째 상태에서는 −15%p다. 수정한 기준의 두 KV 효과 중 작은 값은 −15%p이므로 WIN이 성립하지 않는다.
    또 다른 반례로 상태 출처만 성능을 결정해 네 셀이 각각 80%, 80%, 60%, 60%라면 두 효과가 모두 0이다. 이 경우에도 WIN이 성립하지 않는다. 두 상태에서 모두 KV 교체가 개선될 경우에는 과거 KV의 인과적 기여만 인정한다. 오류가 키, 값, 특정 헤드 중 어디에 생겼는지까지 주장하지 않는다.
  estimand: |
    Δ = min{P(Y_FF=1)−P(Y_FQ=1), P(Y_QF=1)−P(Y_QQ=1)}.
    첫 첨자는 전환 직전 반복 상태의 출처, 두 번째는 과거 KV의 출처다. F는 FP32 상태로 처리한 이력, Q는 GGA+PW 상태로 처리한 이력이다. Y는 동일한 문항이 16,384 토큰 안에 정답으로 종료했는지 나타낸다. 두 차이는 정확히 같은 적격 문항에서 계산한다.
  poc: |
    Qwen3.5-4B, actquant AWQ W4 awqclipstd, KIVI g128+Hadamard KV3, 동일 GPU와 커널 경로를 사용한다. Suite v1의 아직 사용하지 않은 MATH 문항을 무작위 순서로 처리한다. GGA+PW가 8,192 출력 토큰에서 여전히 추론 중인 문항을 등록한다. 목표는 적격 800개다. 실제 적격 수는 미확인이다.
    같은 토큰 이력을 FP32 상태로 다시 처리해 두 번째 캐시를 만든다. 양 경로 모두 동일한 KV3 양자화, 그룹 경계, 위치, 토큰 순서를 적용한다. GGA+PW의 과거 상태와 최근 쓰기 큐를 코덱 정의대로 합쳐 FP32 실행 상태로 변환한다. 네 분기에서 convolution cache와 미완성 KV 그룹은 공통 Q 경로에서 가져온다. 완성된 KV 그룹만 교체한다. 경계의 마지막 입력 토큰은 네 분기에서 다시 처리해 첫 다음 토큰의 로짓도 분기별 상태를 반영하게 한다.
    FF, FQ, QF, QQ 네 분기를 모두 이후 FP32 상태와 동일 KV3 규칙으로 자연 종료 또는 16K까지 실행한다. 같은 문항에는 같은 난수열을 사용한다. finalize87로 채점하고 한도 도달은 0점 처리한다. 문항별 정답, 오답, 미종료, 생성 토큰 수, 경계 직후의 종료 토큰 로짓과 생성 경로를 기록한다. 로짓은 캐시 교체 검증과 후속 원인 분석에 사용한다.
    먼저 한 문항으로 자기 캐시 재설치와 PW 합산의 동등성을 확인한다. 다음으로 별도 개발 문항 64개에서 적격률, 실행 속도, 두 비교의 불일치율을 확인한다. 이 단계는 효과에 따른 후보 탈락에 사용하지 않는다. 적격률과 속도가 허용하면 같은 GPU 종류 4장으로 본 실험을 진행한다.
    다른 코덱이 손실을 제거할 가능성도 먼저 확인한다. 특히 같은 메모리에 들어오는 FP16 상태, BF16 확률적 반올림, LeapQuant 또는 GGA+PW의 정확한 구현이 기존 손실을 제거하면 이 복구법의 실용적 우선순위를 낮춘다. 실제 코덱 값이나 PW 큐 복원이 틀리면 구현 문제로 판정한다.
  win_kill: |
    두 쌍의 차이에 문항 단위 동시 95% 신뢰구간을 적용한다. 두 하한이 모두 +5%p를 넘으면 WIN이다. 이후 공동 배분 탐색에 과거 KV 복구 비용과 복구 가능 범위를 포함한다.
    두 효과 중 하나의 상한이 +5%p 미만이면 제안한 양쪽 상태 공통 복구 가설은 KILL이다. 특히 FP32 상태에서의 효과 상한이 +5%p 미만이면 이 조건에서 과거 KV를 다시 쓰는 일반 복구법을 폐기하고 실행 상태 보호에 집중한다. FP32 상태에서만 효과가 크면 상태와 KV의 조합 의존성이 남으므로 그 결과를 별도 기록한다.
    두 효과의 구간이 모두 [−5,+5]%p 안에 있으면 실용적 동률로 보고 비용이 작은 상태 단독 전환을 선택한다. 나머지는 미결이다. 5%p는 E-0108의 25–28%p 격차 중 약 1/5을 회복해야 재실행을 검토할 가치가 있다는 이번 제안의 실용 기준이다. E-0108의 수치를 MATH 개입 효과의 예상값으로 사용하지 않는다.
    적격 문항 부족, 캐시 재설치 오류, 재현되지 않는 기준 손실은 실행 가능성 결과로 기록한다. 이 실험의 WIN은 공동 복구 방법의 배포 승리를 뜻하지 않는다. 배포 판단에는 동일한 실측 피크에서 최선의 정적 셀, GGA+PW, PM-KVQ+FP32 상태, StateTier 방식, 동등 예산의 최신 상태 코덱을 상대로 하는 독립적인 전향 비교가 필요하다.
  arithmetic: |
    공개 Qwen3.5-4B 설정상 상태 값은 24×32×128×128 = 12,582,912개다. FP32는 48 MiB, GGA+PW 5.784비트는 약 8.68 MiB다. 전환에는 약 39.32 MiB의 추가 상태 공간이 든다.
    KV는 토큰당 8×2×4×256 = 16,384개 원소다. KV3의 순수 코드 비용은 토큰당 6,144바이트로 8K에서 48 MiB, 16K에서 96 MiB다. 메타데이터와 최근 BF16 그룹을 제외한 합계는 8K의 Q 경로 56.68 MiB, F 경로 96 MiB, 16K의 네 연속 생성 분기 각각 144 MiB다. 실제 피크에는 입력 토큰, 그룹별 스케일·제로, convolution cache, PW 변환 공간, 분기 보관 공간을 추가한다.
    따라서 시퀀스별 16K 피크만 적용하면 처음부터 KV3+FP32를 쓰는 방법도 들어간다. 조기 상태 압축 자체의 경제적 이득은 입증되지 않았다. 이 사실 때문에 먼저 진단 실험으로 제한했다.
    적격 문항 800개에서 짝지은 불일치율이 0.25라면 각 차이의 동시 양측 95% 근사 반폭은 2.24×√(0.25/800) = 3.96%p다. 불일치율 0.40이면 5.01%p다. 불일치율 0.25는 설계 가정이다. 두 효과가 약 9%p 이상이어야 5%p 하한을 넘길 가능성이 있다. 5%p 근처의 실제 효과는 미결일 수 있다.
    MATH 전체 test 5,000개를 상한으로 잡으면 등록용 생성 5,000×8,192, 재처리 800×8,192, 네 분기 800×4×8,192로 최대 약 7,373만 토큰 위치다. 입력 처리와 검증 비용은 별도다. 모든 위치를 보수적으로 3,500 tok/s로 계산하면 약 5.85 GPU-h, 4장 병렬의 순수 계산 시간은 약 1.46시간이다. 3,500은 CHARTER D3의 이전 상태 엔진 처리량에 근거한 계획값이며 캐시 교체 실행 속도는 미측정이다. 실제 4시간 내 완료 여부는 개발 실행에서 측정한다. 적격 800개를 얻으려면 전체 5,000개가 사용 가능해도 적격률이 최소 16%여야 한다. 기존 사용 문항을 제외하면 필요한 비율은 더 높다.
```

```searches
searches:
- {query: "\"cache\" \"splice\" Qwen3.5-9B Qwen3.8 recurrent state prefill 1.31x arxiv values hybrid", where: "웹 검색 및 arXiv 원문 표 23", hits: ["arXiv:2611.09709 RidgeFill"], open: "근사 prefill에서 KV 교체 효과가 컸다. 실제 저비트 상태가 만든 KV와 자연 생성의 정답 종료율은 검증하지 않았다."}
- {query: "hybrid precision cache repair re-prefill KV recompute reasoning prefix continuation divergence quantization recovery decoding after:2026-11-01", where: "웹 검색", hits: [], open: "동일한 저비트 생성 이력에서 반복 상태와 KV 출처를 교차해 장기 정답 종료를 측정한 연구를 확인하지 못했다."}
- {query: "2611.01909 2611.40077 2611.12127 recurrent query construction memory decay stochastic rounding", where: "arXiv 논문별 원문 및 초록", hits: ["arXiv:2611.01909 Who Asks, Who Answers", "arXiv:2611.40077 Forget Faster, Think Shorter", "arXiv:2611.12127 Lost in Rounding"], open: "질의 구성, 기억 감쇠, 반올림 편향은 각각 선행 근거가 있다. 이들 설명과 과거 KV의 독립적인 기여를 같은 생성 이력에서 구별할 필요가 있다."}
- {query: "Qwen3.5-4B config linear_num_value_heads head_dim num_key_value_heads", where: "Qwen 공식 Hugging Face config.json", hits: ["Qwen/Qwen3.5-4B"], open: "모델 구조로 코드 저장량을 계산할 수 있다. 실제 패킹 엔진의 작업 공간과 피크는 별도 측정이 필요하다."}
- {query: "Hendrycks MATH dataset 7500 training 5000 test", where: "arXiv 원 논문", hits: ["arXiv:2103.03874 Measuring Mathematical Problem Solving With the MATH Dataset"], open: "공개 test 크기는 확인했다. 프로젝트에서 사용하지 않은 적격 문항 수는 미확인이다."}
refs:
- {id: "arXiv:2611.09709", title: "RidgeFill: Training-Free Late-Layer Cache Fill for Faster Prefill", url: "https://arxiv.org/html/2611.09709v1", checked: "2026-12-13"}
- {id: "arXiv:2611.01909", title: "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", url: "https://arxiv.org/abs/2611.01909", checked: "2026-12-13"}
- {id: "arXiv:2611.40077", title: "Forget Faster, Think Shorter: Efficient Reasoning from Recurrent Memory in Hybrid Language Models", url: "https://arxiv.org/abs/2611.40077", checked: "2026-12-13"}
- {id: "arXiv:2611.12127", title: "Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", url: "https://arxiv.org/html/2611.12127v1", checked: "2026-12-13"}
- {id: "Qwen/Qwen3.5-4B", title: "Qwen3.5-4B config.json", url: "https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json", checked: "2026-12-13"}
- {id: "arXiv:2103.03874", title: "Measuring Mathematical Problem Solving With the MATH Dataset", url: "https://arxiv.org/pdf/2103.03874", checked: "2026-12-13"}
papers:
- {id: "arXiv:2611.09709", title: "RidgeFill: Training-Free Late-Layer Cache Fill for Faster Prefill", date: "2026-11", result: "Qwen3.5-9B 표 23에서 근사 prefill의 추가 손실은 +0.024 nats였다. 정확한 키로 교체하면 25.8%, 값은 52.0%, 둘을 함께 교체하면 91.5% [87.8,94.7]가 회복됐다.", assumption: "상위 반복층의 근사 상태를 유지하고 어텐션 캐시만 교체해 개별 구성요소의 효과를 측정할 수 있다.", endpoint: "원거리 문맥 의존 토큰의 손실과 캐시 교체에 따른 회복률", open: "저비트 반복 상태가 자연 생성 중 작성한 과거 KV의 정답 종료 효과", contradicts: ""}
- {id: "arXiv:2611.01909", title: "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", date: "2026-11", result: "서로 다른 질문의 Address 표현을 이식하면 검색 대상이 97–99% 바뀌었다. Granite의 Address 블록을 Qwen의 블록으로 교체했을 때 검색 정확도가 92–94%로 회복됐다.", assumption: "반복층이 조회 대상을 담은 표현을 만들고 어텐션이 해당 질의로 정보를 읽는다.", endpoint: "Qwen3.5와 Granite4.0의 합성 검색 및 표현 이식", open: "현재 질의 복구만으로 긴 저비트 생성의 종료 손실이 회복되는가?", contradicts: ""}
- {id: "arXiv:2611.40077", title: "Forget Faster, Think Shorter: Efficient Reasoning from Recurrent Memory in Hybrid Language Models", date: "2026-11", result: "Qwen3.5 2B–9B에서 감쇠율을 두 배로 조정하면 MATH-500 추론 길이가 11.7–18.6% 감소했다. 2B MATH-Dev 정확도는 66.5%에서 76.0%로 증가했다.", assumption: "반복층의 기억 감쇠 속도가 추론 지속 시간에 영향을 준다.", endpoint: "감쇠율을 직접 바꾼 뒤 생성 길이와 정답률", open: "가중치를 고정하고 상태·KV 정밀도만 바꿀 때 같은 경로가 작동하는가?", contradicts: ""}
- {id: "arXiv:2611.12127", title: "Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", date: "2026-11", result: "Qwen3.5-9B에서 BF16 RTN은 한도 도달을 118→223개로 늘리고 정확도를 85.6→70.8%로 낮췄다. 동일 폭의 확률적 반올림은 113개와 85.6%를 기록했다.", assumption: "저장 폭을 유지하면서 반올림 편향을 없애면 장기 실행 상태의 손실을 완화할 수 있다.", endpoint: "32K 자연 생성의 정답률, 길이와 한도 도달 수", open: "GGA+PW와 저비트 KV를 함께 사용하는 4B의 16K 생성에서도 같은 해결책이 충분한가?", contradicts: ""}
```

```leads
leads:
- "배포 방법으로서의 공동 재실행은 보류한다. 시퀀스별 피크가 같으면 처음부터 FP32 상태를 유지하는 방법이 강한 대안이다. 재실행이 KV 정밀도나 동시 처리량에서 얻는 실제 이득은 아직 확인되지 않았다."
- "독립 대안으로 반복 상태에 따라 KV 키의 혼합 정밀도를 달리하는 방법을 검토했다. PN-Mix와 Address 개입이 근거를 제공하지만 현재 자료에서는 같은 비용으로 두 방법이 서로 다른 배분을 선택하고 그 선택이 장기 정답률을 바꾸는 구체적인 사례를 확정할 수 없었다."
```

**검증하지 못한 근거**는 새 MATH 문항의 실제 적격 수, 네 분기의 정답 불일치율, GGA+PW 상태 복원 정확도, 패킹 엔진에서의 분기 실행 속도와 피크 메모리다. 특히 E-0082의 부정 결과 때문에 이번 후보의 성공 가능성을 높게 전제하지 않았다. 현재 제안의 우선 가치는 공동 복구에 연구 자원을 투입할 근거가 있는지 직접 판정하는 데 있다.