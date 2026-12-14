```gate
gate:
- id: "K1"
  verdict: REJECT
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-15. 기존 검색 재사용(2026-12-15 원문 확인) 'closed-form error propagation linear recurrence quantization stationary variance per-head sensitivity long horizon allocation', 'recurrent state quantization error accumulation decay time constant gated DeltaNet rounding bias'. 추가 검색 'after:2026-12-14 hybrid joint KV recurrent state mixed precision finite horizon GDN bias allocation stochastic rounding Qwen3.5', 'hybrid KV state joint budget bf16 stochastic rounding mixed heads horizon weighted allocation 2026 arxiv'."
  nearest: "arXiv:2609.30950 §2–3 Proposition 1 및 Correlated rounding errors, arXiv:2611.38968 §4.2 및 층별 민감도 검증. 내부 E-0121 p1 running probe, E-0128 p3 탐색 구현, E-0118 p5–6 미확정 관측, E-0074 done/C-0157 parked."
  shown: "2609.30950은 영평균이고 쓰기 사이에 상관이 없는 잡음에서 감쇠에 따른 정상상태 읽기 오차를 유도했다. 2K 모의실험에서 결정적 반올림의 시차 1 상관은 최대 0.23이고 독립 잡음 모형은 균일 4비트 대비 이득을 1.7–2.6배 과대평가했다. HybridQuant에서는 4B 단일 층 민감도의 80%가 한 초기 층에 몰렸고 반감기와의 상관은 확인되지 않았다. E-0121의 짧은 보정 JNT는 K3-fp32를 이기지 못했다. E-0128은 기존 비용으로 같은 바이트 분할을 0.08초에 구했다. E-0118의 41개 셀에서 마지막 512토큰 JSD와 정확도의 순위상관은 −0.95였지만 첫 512토큰은 +0.07이었다. E-0074는 느린 헤드를 보호하는 방향을 지지했으나 GGA+PW가 그 보호법보다 우수했다."
  open: "짧은 보정에서 추정한 편향과 감쇠를 장기 비용으로 변환하면 동일한 공동 탐색에서 짧은 편향 보정과 가장 좋은 정적 배분을 모두 이기는가. 기존 연구와 내부 기록에는 이 비교가 없다."
  reason: "첫째, 정적 경쟁군에서 96·128 MB의 S30과 160 MB의 S20을 처음부터 제외한다. E-0118에서 128 MB의 S20과 S30 차이는 0.5점이고 새 실행 경로에서는 순위가 확정되지 않았다. 제외한 S30이 128 MB에서 선택된 정적 기준보다 4점 높고 DP가 그 기준보다 3점 높으면 WIN이어도 S30을 채택해야 한다. 둘째, 두 DP가 모두 이겼을 때 T512μ−T16K의 구간이 [−2.4,−0.2]라면 T16K를 채택하지만 허용 손실 2점 안에 있는 값과 밖에 있는 값이 모두 가능하다. 이 결과로 장기 외삽이 필요하다는 결론을 내릴 수 없다. 셋째, 전체 셀 순위상관이 −0.7보다 약해도 각 상한의 최적 셀을 정확하게 고를 수 있어 Step 0 KILL은 필요한 선택 능력을 기각하지 못한다. 제안 비용은 최대 57.6 GPU-h다. 독립 단위는 550문제이며 같은 문제의 세 상한과 세 시드는 묶어야 한다. 두 계획이 한 상한에서만 다르면 제안서 자체의 SE 1.0 가정에서도 95% 반폭은 1.96점이고, 실제 동률에서 2점 비열등성을 보일 확률은 약 52%다. 93%를 일반화할 수 없다. 문제별 공분산은 missing in packet이므로 정밀도 자체를 기각 근거로 쓰지 않았다."
  contribution: "승리하면 짧은 보정에서 장기 누적 오차를 예측해 한 번의 공동 탐색으로 여러 메모리 상한의 정적 최선안을 넘는 방법과 외삽의 필요성을 정한다. 패배하면 이 두 가지 비용식으로 만든 공동 배분을 해당 모델과 상한에서 폐기하고 정적 배분을 유지한다."
  repair: "모든 적격 정적 경쟁안을 같은 경로에 넣고, 전체 순위상관에 의한 조기 폐기를 없앤다. 외삽의 실용적 우위와 짧은 비용식의 비열등성에 같은 2점 경계를 적용한다. 두 비용식의 실패로 모든 보정 기반 DP를 폐기하지 않는다."
  accept_if: ""
  design: "개발용 첫 시험은 2K 보정과 A0 프로필에 1.2 GPU-h를 쓰고, CPU에서 두 DP의 전체 전선과 기존 41셀 중 상한별 최선 대비 후회를 계산한다. 120문제×3시드×3상한에서 T16K, T512μ, 기존 짧은 JNT 비용의 동일 DP, K3-fp32, S20, S30, K3×S20을 바이트 적격인 경우 모두 같은 E125_FQ 경로로 실행한다. 중복 계획은 한 번만 실행한다. 최대 21 arm-cap으로 13.8–22.2 GPU-h다. 1문제 검증 뒤 16K까지 생성하며 문제 단위로 묶어 상한별 정답·종료·루프·후반 로짓 오차를 기록한다. 정적 경쟁안 전체와의 짝차이에서 한 DP가 +3점 이상이고 상한별 −2점 하한 조건을 점추정으로 충족하면 독립 판정으로 진행한다. 두 DP 모두 가장 강한 정적 경쟁안 대비 상측 신뢰한계가 +3점 미만이면 폐기한다. 그 사이는 보류한다. 두 DP의 계획이 다른 상한에서만 T512μ−T16K를 계산하고 하한 >−2이면 짧은 방식, 상한 <−2이면 외삽 방식, 그 사이는 미결로 둔다. 계획이 모두 같으면 외삽의 선택상 이득은 0이다. 개발 문제별 차이의 공분산과 실제 처리량으로 남은 64 GPU-h 안의 독립 판정 규모를 결정한다. 벤치마크 결과는 비용 보정에 사용하지 않는다."

- id: "K2"
  verdict: PARK
  class: moderate
  pattern: ""
  parent: ""
  missing: "실제 두 작성 블록에서 출발한 공통 A0의 잔여 길이 차이가 설명할 수 있는 역전의 상한이, 확보 가능한 문제 수에서 5점 역전을 판정할 만큼 작은가. 가장 싼 측정은 1문제 재생 확인 후 64개 개발 문제에서 두 블록 각각의 A0 후속 생성을 같은 난수로 짝지어 실행하고, 사전에 고정한 길이 변수와 미종료 상태의 불일치율 상한 및 적격 쌍 수를 함께 산출하는 것이다. 8,192토큰 잔여·1,000 tok/s 가정에서 한 쌍씩의 참조 생성은 최대 0.29 GPU-h다. 원안의 작성·수신 비용을 비례 적용하면 약 1.46 GPU-h가 추가된다. 유효한 편향 상한과 문제별 짝분산을 적용한 판정이 전체 64 GPU-h 안에 가능하면 교차 시험을 진행한다. 상한이 너무 크거나 적격 쌍이 부족하면 이 범위에서 중단한다. 성긴 길이 구간의 일치율만으로는 진행하지 않는다."
  searched: "2026-12-15. 기존 검색 재사용(2026-12-15 원문 확인) '2612.11997 compression non-termination identical prefixes; cache quantization termination forced answer', 'hybrid recurrent state KV cache joint allocation, precision history, Qwen3.5, long decode'. 추가 검색 'writer reader reasoning remaining length KV state quantization trajectory reversal after:2026-12-14', 'Remaining Count Probe reasoning length github 2607.05316'."
  nearest: "arXiv:2612.11997 본문 writer–reader swap 및 공개 범위 부록, arXiv:2607.05316 §2·표 3·그림 2 및 github.com/mamerzouk/llm-output-length의 train_offline.py와 evaluate_probes.py, arXiv:2610.34350 §5.1 그림 2·표 1, arXiv:2611.38968 §4.2. 내부 E-0111 locked/unreviewed, 이력상 audit pass(kill), E-0118 p6 미확정."
  shown: "2612.11997은 같은 접두사에서 압축 모델의 루프 진입이 늘어남을 보였다. 작성기와 수신기를 교차한 수치는 저자 요청으로만 제공되며 대상은 밀집 모델과 압축 모델이다. 2607.05316의 Llama-3.1-8B/GSM8K 자연 종료 표본에서 잔여 길이 예측 MAE는 34.5토큰이고 중앙값 기준은 70.2다. 2610.34350은 뒤의 199토큰을 유지해도 첫 토큰 교체가 잔여 추론 길이를 바꾼다고 보였다. E-0111에서 144.83 MB의 PK와 LS는 60.3%와 60.7%였고 기존 다섯 정책의 문제별 교차검증 선택은 PK 대비 −0.2점 [−1.2,+1.0]이었다. 이 선택은 작성 블록 이후의 정보를 사용하지 않았다."
  open: "동일 문제·위치·최대 메모리에서 실제 작성 블록별 공통 참조 잔여 길이의 차이로 설명할 수 있는 범위를 넘어서 두 수신 배분의 순위가 양방향으로 5점 이상 바뀌는가. 미공개 교차 실험은 대상과 배분이 달라 이 질문을 결정하지 않는다."
  reason: "수정안은 잔여 길이만으로도 생길 수 있는 역전을 승리에서 제외하므로 원래의 반례는 해소된다. 다만 그 보정이 가능한지는 아직 모른다. 잔여 길이만의 함수인 수신기 정확도 차이가 [−1,1]에 있으면 두 역사에서 부호를 뒤집은 이득 중 작은 값은 두 잔여 길이 분포의 총변동거리 이하이다. 같은 난수로 짝지은 두 참조 길이의 불일치 확률은 그 거리의 보수적 상한을 준다. 이 계산은 문제별로 적용한 뒤 평균해야 하며 예측값의 평균 오차만으로 대체할 수 없다. 64쌍에서 불일치가 0이어도 단측 95% 상한은 약 4.6점이므로 개발 화면만으로 5점 역전을 인증할 수는 없다. 제안의 556문제와 20% 불일치 가정에서는 보정 전 동시 반폭이 약 4.3점이다. 실제 7점 역전을 판정하려면 보정 전에도 약 2,510문제가 필요하고 작성·수신만 약 57.3 GPU-h다. 59회 참조 생성의 149 GPU-h는 특정 검증법의 비용으로 모든 설계의 하한은 아니다. 따라서 기각보다 타당성 측정이 맞다. 이 결과가 바꾸는 결정은 배분기에 궤적 정보를 추가할 연구 가치이며 실제 배분법의 우위까지 증명하지는 않는다."
  contribution: "승리하면 잔여 길이만으로 공동 배분을 결정하는 모형이 놓치는 생성 이력의 효과를 보이고 궤적 기반 배분 연구를 정당화한다. 패배하면 해당 작성기 쌍·상한·시점에서 5점 이상의 양방향 역전을 근거로 궤적 정보를 요구하는 주장을 폐기한다."
  repair: "공통 참조의 잔여 길이를 자연 종료 시점과 상한 미종료 표시로 명시하고 그 관측 범위에 결론을 한정한다. 전체 잔여 길이 분포를 대상으로 하려면 검열된 꼬리까지 포함한 보수적 상한을 사용한다."
  accept_if: ""
  design: "개발 64문제에서 수신 결과를 보기 전에 길이 변수와 적격 조건을 고정한다. 작성 블록 두 개 각각에 공통 A0, KV 중심 수신기, 상태 중심 수신기와 적격한 공통 최선 배분을 적용한다. 공개 길이 예측기는 선별 비용을 줄이는 데만 쓰고 독립 참조로 오차를 검증한다. 위의 불일치 상한과 동시 신뢰구간을 합친 뒤 양방향 하한이 모두 +5점을 넘는 결과를 64 GPU-h 안에서 식별할 수 있을 때만 본시험으로 간다. 한 방향의 상한이 +5점 미만이면 해당 역전 주장을 폐기한다. 나머지는 보류하며 공통 배분이나 길이만 쓰는 배분이 실용적으로 동등하면 더 싼 쪽을 유지한다."

- id: "K3"
  verdict: REJECT
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-13 기존 검색 'Lost in Rounding bf16 recurrent state'. 2026-12-15 원문 확인 및 기존 검색 재사용 'bf16 recurrent state stochastic rounding Qwen3.5 KV cache quantization memory budget long reasoning after:2026-11-15', 'arXiv 2610.15139 stochastic rounding recurrent state INT4'. 추가 검색 'after:2026-12-14 hybrid joint KV recurrent state mixed precision finite horizon GDN bias allocation stochastic rounding Qwen3.5', 'hybrid KV state joint budget bf16 stochastic rounding mixed heads horizon weighted allocation 2026 arxiv'."
  nearest: "arXiv:2611.12127 §3·§6 및 정수 해시 구현 부록, arXiv:2611.38968 §7.3, arXiv:2609.39185 저불일치 디더 비교, arXiv:2610.39931 표 7–8. 내부 E-0118 p2·p3·p5 미확정, E-0100 audited hold, E-0121 p1 running probe, E-0125 경로 검증."
  shown: "Lost in Rounding은 9B의 32K 수학 생성에서 같은 bf16 폭의 해시 SR로 정답률을 70.8%에서 85.6%로 회복하고 상한 도달을 223건에서 113건으로 줄였다. FP32는 118건이었다. 구현은 디코드 단계마다 새 시드를 사용한다. HybridQuant의 0.8B 4비트 SR은 오히려 +5.248 nats였다. 저불일치 디더는 1.4B 이하 모델의 15개 KL 비교에서 SR보다 11–49% 좋았으나 GDN 장기 정답률 비교는 없다. GGA@4+PW-S8은 4B에서 5.784비트로 69.83%를 기록했다. E-0118의 ALL16은 128·160 MB에서 S20에 각각 5.8·5.6점 뒤졌다. E-0100은 기존 반올림에서 측정한 상태 압축 비용이고 SR을 시험하지 않았다."
  open: "4B W4에서 KV와 상태의 총비용을 고정할 때, 같은 상태 예산으로 더 많은 헤드를 bf16-SR로 보호하는 것이 최선의 fp32 보호 및 동일 배치 RN보다 유리한가. 공개된 9B 동일 폭 결과는 이 예산 교환을 결정하지 않는다."
  reason: "현재 WIN은 실제 채택할 반올림 방식의 우위를 보장하지 않는다. 두 상한 모두 SR이 기존안보다 +3.1점이고 RN이 +2.2점이면 SR의 WIN을 충족해도 1점 규칙에 따라 RN을 채택한다. 채택안은 연구가 정한 +3점 기준을 통과하지 못한다. 반대로 RN이 +5점이고 SR이 +2점이면 SR WIN도 최선 16비트 KILL도 성립하지 않아 우수한 RN을 놓친다. 30 MB안은 전 헤드 bf16에 남은 약 3.2 MB를 fp32로 쓰므로 승리해도 fp32 보호가 불필요하다는 결론은 나오지 않는다. 또 E-0121에서 강한 K3-fp32를 같은 총상한에서 제외했으므로 보호법의 승리와 공동 배분의 채택을 구분해야 한다. 제안의 34 GPU-h는 세 방식의 비용을 포함하지만 550문제에 걸친 시드·상한 공분산은 missing in packet이다. 1.4점 반폭은 독립성 가정 아래의 전망이다. 정밀도 부족을 기각 근거로 쓰지 않았다."
  contribution: "승리하면 정밀 상태 헤드에 지불하던 바이트를 더 넓은 16비트 보호에 써서 공동 메모리 상한에서 장기 정답률을 높일 수 있음을 보인다. 패배하면 해당 4B 모델과 두 예산에서 시험한 16비트 보호 방식으로 기존 fp32 보호를 대체하는 선택을 폐기한다."
  repair: "SR과 RN을 각각 독립적인 채택 후보로 판정하고 실제로 채택하는 방식이 +3점 기준을 만족하게 한다. 30 MB의 혼합안과 fp32를 완전히 없앤 안을 구분한다. 같은 총상한의 K3-fp32 및 적격한 최선 정적 공동 배분을 포함한다. 편향 원인은 별도 진단으로 남기고 패배 범위를 시험한 방식으로 한정한다."
  accept_if: ""
  design: "첫 시험은 CPU에서 실제 헤드별 교체 비용과 PW 큐를 계산한 뒤 1문제에서 매 단계 새 시드의 해시 SR과 RN의 저장값을 검증한다. 120문제×3시드×2상한에서 S20, S30, SB20-SR, SB20-RN, SB30-SR, SB30-RN, K3-fp32, K3×S20을 적격한 경우 실행한다. 30 MB에서 fp32 제거를 주장하려면 잔여 바이트를 KV에 돌리는 ALL16-SR과 ALL16-RN도 포함한다. 최대 20 arm-cap으로 제안 단가에서 약 16 GPU-h이고 0.6–1시간 범위에서는 12–20 GPU-h다. 같은 장치·경로와 16K 생성으로 문제별 짝차이를 구한다. 실제 채택할 후보가 상한별 최선 기존안 대비 합산 +3점 이상이고 각 상한에서 +1점 이상이면 독립 판정으로 간다. RN이 SR보다 1점 이내라는 이유로 RN을 택할 때도 RN 자체가 이 조건을 만족해야 한다. 모든 후보의 동시 상측 한계가 +3점 미만이면 시험한 대체안을 폐기하고 그 사이는 보류한다. 별도 진단은 같은 헤드 배치에서 SR과 RN의 누적 평균오차·분산·후반 로짓·루프·상한 도달을 비교한다. SR이 평균오차를 줄이지 않거나 RN도 같은 이득을 내면 편향 제거 설명은 채택하지 않는다. 남은 예산은 개발 문제별 공분산과 실제 처리량으로 계산한다."
```

```searches
searches:
- query: "after:2026-12-14 hybrid joint KV recurrent state mixed precision finite horizon GDN bias allocation stochastic rounding Qwen3.5"
  where: "Web / arXiv"
  hits: ["arXiv:2611.12127 Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"]
  open: "여러 공동 상한에서 유한 길이 비용과 편향 비용을 비교하거나 16비트 보호 범위를 교환한 새 결과를 발견하지 못했다."
- query: "hybrid KV state joint budget bf16 stochastic rounding mixed heads horizon weighted allocation 2026 arxiv"
  where: "Web / arXiv"
  hits: ["arXiv:2609.30950 Low-Bit Recurrent States in Hybrid Language Models", "arXiv:2611.12127 Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer"]
  open: "장기 생성에서 KV와 상태를 함께 선택한 동일 비용 비교가 남는다."
- query: "writer reader reasoning remaining length KV state quantization trajectory reversal after:2026-12-14"
  where: "Web / arXiv"
  hits: ["arXiv:2612.11997 How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination"]
  open: "작성 블록별 잔여 길이를 통제한 공동 배분 역전의 공개 판정은 확인되지 않았다."
- query: "Remaining Count Probe reasoning length github 2607.05316"
  where: "arXiv / GitHub"
  hits: ["arXiv:2607.05316 How Much is Left? LLMs Linearly Encode Their Remaining Output Length", "github.com/mamerzouk/llm-output-length"]
  open: "W4 Qwen3.5-4B 장기 추론의 검열된 잔여 길이와 배분 역전 편향의 상한."
- query: "2610.34350 first token prefix preserving remaining reasoning length"
  where: "arXiv 원문 §5.1"
  hits: ["arXiv:2610.34350 Beyond the Opening: Tracing the First Token’s Persistent Influence on Reasoning Length"]
  open: "첫 토큰 개입으로 생기는 길이 차이를 넘어 KV와 상태의 배분 순위가 바뀌는가."
refs:
- {id: "arXiv:2607.05316", title: "How Much is Left? LLMs Linearly Encode Their Remaining Output Length", url: "https://arxiv.org/html/2607.05316", checked: "2026-12-15"}
- {id: "arXiv:2610.34350", title: "Beyond the Opening: Tracing the First Token’s Persistent Influence on Reasoning Length", url: "https://arxiv.org/html/2610.34350", checked: "2026-12-15"}
papers:
- id: "arXiv:2607.05316"
  title: "How Much is Left? LLMs Linearly Encode Their Remaining Output Length"
  date: "2026-07"
  result: "표 3에서 Llama-3.1-8B/GSM8K의 토큰별 잔여 길이 예측 MAE는 34.5토큰, 중앙값 기준은 70.2토큰이다. 자연어 데이터로 학습한 예측기는 교차 데이터 평가 44개 중 29개에서 해당 평가 데이터의 중앙값 기준을 이겼다."
  assumption: "은닉 상태에서 잔여 길이를 선형으로 읽을 수 있으며 주요 오차 평가는 자연 종료한 생성에 조건을 둔다."
  endpoint: "자연 종료한 생성에서 매 토큰의 잔여 길이 절대오차와 데이터 간 전이."
  open: "긴 추론에서 상한에 도달한 표본을 포함한 검증, W4 하이브리드의 블록별 참조 길이, 인과 비교에 쓸 잔여 편향 상한."
  contradicts: ""
- id: "arXiv:2610.34350"
  title: "Beyond the Opening: Tracing the First Token’s Persistent Influence on Reasoning Length"
  date: "2026-10"
  result: "§5.1에서 첫 토큰 뒤의 199개 토큰을 고정해도 잔여 길이 변화가 지속됐다. 표 1의 Qwen-7B 장→단 교체에서 원래 잔여 1,019토큰이 To 교체 시 483토큰, First 교체 시 347토큰으로 줄었다. 정답률은 각각 94.8%, 93.7%, 94.5%였다."
  assumption: "후속 접두사 텍스트를 고정하고 첫 토큰만 바꿔 지속 효과를 측정한다. 8,192토큰 관측 상한에서 미완료 표본은 관측 길이로 유지한다."
  endpoint: "GSM8K의 고정 접두사별 후속 생성 길이와 정답률, 조건별 세 번의 생성."
  open: "작성 블록의 잔여 길이가 같을 때도 하이브리드 KV와 상태 배분의 선호가 역전되는지 여부."
  contradicts: ""
```