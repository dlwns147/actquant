# 가치 게이트 결과 (배치 261215-0145-jointmodel)

후보 세 개 모두 통과하지 못했습니다(PASS 0 / MERGE 0 / PARK 0 / REJECT 3).
- **K1**: 질문 가치는 중간(moderate)입니다. 남은 반론이 모두 시험 설계에 관한 것이라 아래 `design`에 적은 첫 시험으로 넘어갑니다.
- **K2**: 증분(incremental)으로 보고 작성자에게 돌려보냅니다.
- **K3**: 증분(incremental)으로 보고 작성자에게 돌려보냅니다.

**신규성 검색.** 기록의 검색 이력을 그대로 다시 썼습니다. K3 쪽은 2026-12-14 검색이고, K1 쪽은 2026-12-15의 2609.30950 검색입니다. 그 뒤에 나온 논문은 웹 검색 두 번으로 확인했는데, 새 경쟁 논문은 없었습니다.

## K1: 생성 길이(horizon)까지 늘려 잡은 비용 대 짧은 구간 비용 + 반올림 편향 항(μ)
- **질문 가치.** 이 질문은 D-104(탐색은 한 번만)와 D-105(공동 수학 모델)의 핵심입니다. 이기면 "모델에서 유도한 단위 비용으로 탐색 한 번 → 메모리 상한별 고정 셀을 대체"가 되고, 지면 hybrid 장문 출력에서 단위 보정 DP가 은퇴합니다. 2609.30950은 state 정상상태 가중치를 NLL로만 쓰고, KV 항도 생성 길이 외삽도 없습니다. 그래서 신규성은 열려 있습니다.
- **설계 결함 1: KV 비용과 state 비용의 환율(F_h/F_l)을 어떻게 정하는지 패킷에 없습니다.** JNT가 실패한 지점이 바로 "환율 하나를 맞춘" 부분입니다. 이 환율을 41개 MATH 셀에 맞추면 D-005(벤치마크 데이터로 보정 금지)를 어기고, Step 0 순위 검사도 순환 논리가 됩니다.
- **설계 결함 2: 생성 길이 효과와 KV/state 바이트 비율 효과가 섞입니다.** DP-T16K는 state 비용을 전반적으로 올려 바이트를 state 쪽으로 옮길 수 있습니다. E-0118에서 160 MB에서는 S30이 S20보다 낫습니다. 그러면 "슬로 헤드를 생성 길이 기준으로 매겨야 한다"는 결론을 바이트 비율 하나로도 설명할 수 있습니다. 이 원인 주장은 진단용 대조로 따로 떼야 합니다. 비교 대상은 짧은 비용 DP에 DP-T16K의 바이트 비율을 강제한 계획입니다.
- **설계 결함 3: 장문 입력 무손실 검사가 없습니다.** CHARTER 12행은 장문 입력에서 손실이 없어야 한다고 요구합니다. 그런데 출시 판정이 MATH만으로 내려집니다.
- **검정력 계산의 문제.** "P(LB > −2) ≈ 0.93"은 세 상한 모두에서 두 DP의 선택이 다를 때만 성립합니다. 한 상한에서만 다르면 SE가 약 1.0이고, 확률은 약 0.5로 떨어집니다.
- **D-009 상한이라는 표현.** Step 0의 41셀 검사는 순위 검사일 뿐, D-009가 말하는 회고적 상한이 아닙니다. 측정되지 않은 계획에는 상한을 계산할 수 없습니다.

## K2: 생성 이력이 남은 추론 길이를 넘어 KV/state 분할을 뒤집는가
- 작성자가 WIN 규칙을 스스로 내렸고, "이 인과 검정만으로는 새 할당기가 나오지 않는다"고 적었습니다. 즉 측정만 하는 질문입니다.
- E-0111(144.83 MB)에 이미 상한이 있습니다.
  - 교차적합 항목별 오라클 {PK, LS, LSP, K3S5, K2}: −0.002 [−0.012, +0.010]
  - A0 길이 사분위 오라클: −0.005 [−0.015, +0.017]
- 그 상한에서는 이력 조건 할당도, 생성 길이 조건 할당도 얻을 여지가 거의 없습니다.

## K3: 16비트 확률적 반올림(SR16) 헤드 대 fp32 헤드 보호
- **질문 성격.** 기존 구성들 중 하나를 고르는 질문입니다.
  - SR16 state는 Lost in Rounding에 이미 있고, Nemotron 3과 vLLM의 `enable_stochastic_rounding`으로 실제 운영에서도 쓰입니다.
  - fp32 헤드와 knapsack 조합은 E-0118 것입니다.
  - 효과에 대한 문헌은 엇갈립니다. Lost in Rounding은 Qwen3.5-9B에서 정확도를 70.8→85.6으로 회복했다고 보고하고, LeapQuant는 같은 9B에서 SR 효과가 작았다고 보고합니다.
  - 그래서 결과가 어느 쪽이든 4B 한 모델에 데이터 점 하나가 더해질 뿐입니다.
- **방향 문제.** 메커니즘 부분(편향 대 분해능)은 K1의 μ 항과 같은 질문입니다. 모델에서 유도한 예측으로 다시 세워야 합니다.
- **포맷 불일치.** 기록에는 "all-fp16 heads + PW queue 26.79 MB"(HISTORY 305행)로 적혀 있는데, 후보는 ALL16을 bf16으로 다룹니다. 손실(deficit)이 fp16 RN에서 측정된 것이라면 도전자도 같은 포맷이어야 합니다. 운영 경로인 vLLM SR도 fp16용입니다.
- **knapsack 사용.** 도전자 arm을 짜는 데 knapsack을 할당기로 씁니다. D-003은 knapsack을 베이스라인으로만 쓰라고 합니다. 이 질문은 할당기가 아니라 codec 대결이라 치명적이지는 않습니다.

```gate
gate:
- {id: "K1", verdict: REJECT, class: moderate, pattern: "", parent: "E-0128 (DP 탐색 PoC 진행 중, estimand 없음; 비용 모델 항은 미시험) / E-0121 p1 JNT", missing: "", searched: "2026-12-15 재사용: 'closed-form error propagation linear recurrence quantization stationary variance per-head sensitivity long horizon allocation'(searches.jsonl 1147), 'recurrent state quantization error accumulation decay time constant...'(1142), 'hybrid linear attention KV cache recurrent state joint compression December 2026'(1144); 신규 2026-12-15 웹: 'horizon-dependent quantization cost recurrent state decay steady-state variance bit allocation KV cache long generation 2026'", nearest: "arXiv:2609.30950 (state 정상상태 readout 가중치로 비트 할당, NLL만, KV 항·horizon 외삽 없음); arXiv:2611.38968 §4.4 (512토큰 손실 고정 후 footprint 외삽); arXiv:2605.08317 RDKV (KV 전용 rate-distortion 비트 할당); 내부 E-0121 p1 JNT 패배(76.4/77.5 @128/160), E-0128 p3 DP 0.08 s, E-0118 p6 last512 ρ −0.95", shown: "짧은 보정 비용 + 환율 하나의 가법 knapsack은 정적 K3-fp32/S20/S30을 이기지 못함; 늦은 창 JSD는 셀 순위를 맞힘; state 정상상태 항의 형태는 공개됨", open: "horizon 외삽 또는 편향 μ 항으로 만든 단위 비용 DP가 같은 상한에서 최선의 정적 셀을 ≥3점 이기는지, 그리고 그 이득이 헤드별 horizon 가격 때문인지 KV/state 바이트 분할 때문인지", reason: "질문은 D-104/D-105의 중심이고 공개 선행이 없다. 그러나 (1) F_h/F_l 환율(JNT가 실패한 바로 그 항)의 산출 방법이 패킷에 없다(missing in packet). 41개 MATH 셀에 맞추면 D-005 위반이고 Step 0가 순환 검사가 된다. (2) '할당기는 생성 길이로 가격을 매겨야 한다'는 결론을 바이트 분할만 바뀐 경쟁 설명도 만족시킨다. DP-T16K가 state 비용을 전체적으로 올려 state 바이트를 늘리는 것만으로(E-0118: 160 MB에서 S30>S20) 이길 수 있다. 짧은 비용 DP에 같은 분할을 강제한 진단 arm이 없다. (3) CHARTER의 '장문 입력 무손실' 관문 없이 MATH만으로 출시가 정해진다. (4) 비열등 검정력 0.93은 세 상한 모두에서 선택이 다를 때만 성립하고, 한 상한만 다르면 약 0.5다.", contribution: "승: 감쇠율 ā와 반올림 편향 μ로 닫힌 형태로 쓴 KV+state 오차 전파 비용으로 한 번 탐색한 DP가 W4 hybrid 장문 추론에서 상한별 최선 고정 구성을 ≥3점 이기며, 승리 원인이 horizon 가격인지 바이트 분할인지 분리된다 / 패: 이 비용 모델로 돌리는 단위 보정 DP는 96-160 MB, Qwen3.5-4B, MATH 16K에서 고정 셀을 못 이기므로 이 범위에서 은퇴한다", repair: "F_h/F_l을 벤치마크가 아닌 2K 보정 텍스트에서 정하는 방법을 명시할 것; DP-T16K 바이트 분할을 강제한 짧은 비용 DP(SM)를 진단 arm으로 추가할 것(horizon 결론은 DP-T16K−SM으로만 판정); 출시 전 장문 입력 무손실 관문(HELMET json_kv + RULER-hard 32K, 선택된 DP 대 PK)을 넣을 것; 선택이 다른 상한 수로 검정력을 다시 계산할 것", accept_if: "", design: "첫 시험. Step 0 (CPU + 약 1.2 GPU-h): 비벤치마크 2K 보정으로 μ, σ, ā, F를 정하고, DP-T16K / DP-T512+μ / SM의 상한별 계획을 고정한다. 41셀 Spearman은 읽기만 한다. 두 DP 모두 ρ > −0.7이면 종료한다. Step 1 (fast path, 개발 120항목 × 3 seed, 96/128/160 MB): DP-T16K, DP-T512+μ, SM(서로 다를 때만), K3-fp32, S20/S30, K3×S20. 약 15-18 arm-cap × 0.8 ≈ 14 GPU-h. 선두 DP 대 PK 장문 입력 확인은 약 2 GPU-h. 계속 조건: 어느 DP든 최선 정적 셀보다 pooled 점추정 ≥ +3(pooled SE 약 1.3), −2 아래인 상한 없음, 장문 입력 손실 없음 → 제안된 Step 2를 그대로 실행한다. 은퇴 조건: 두 DP 모두 pooled 점추정 < +0.5 → 이 범위에서 단위 보정 DP 은퇴. 그 사이: 개발 행의 분산으로 Step 2 크기를 정해 다시 게이트한다. horizon 판독: DP-T16K − SM ≤ 1이면 이득은 바이트 분할 때문이며, 'horizon으로 가격' 주장은 기각한다."}
- {id: "K2", verdict: REJECT, class: incremental, pattern: "measurement-only", parent: "E-0111 (method contest, pass(kill))", missing: "", searched: "2026-12-14 재사용: 'hybrid recurrent state KV cache joint allocation, precision history, Qwen3.5, long decode'(1101), 'arxiv dynamic KV cache quantization irreversible precision promotion replay path dependence...'(1129); 2026-12-15 'autoregressive reasoning token perturbation trajectory recovery quantization first divergence'(1138)", nearest: "arXiv:2607.05316 Remaining Count Probe §2; arXiv:2612.11997 writer-reader 선례; 내부 E-0111 교차적합 항목별 오라클 −0.002 [−0.012, +0.010], A0 길이 사분위 오라클 −0.005 [−0.015, +0.017] @144.83 MB", shown: "144.83 MB에서는 항목별 레시피 선택도, 남은 길이(A0 길이) 조건 선택도 PK를 넘는 이득을 내지 못한다", open: "다른 상한(E-0118 160 MB 길이 구간 부호 반전)에서 이력 조건 분할의 회고적 상한", reason: "작성자가 WIN을 내렸고 '인과 검정만으로는 할당기가 나오지 않는다'고 명시했다. 어떤 결과든 할당 결정은 바뀌지 않는다. 같은 결정에 대해 E-0111의 항목별 오라클 상한이 이미 0 근처다. 작성자 산술로도 7점 반전을 판정하려면 대조당 약 2,510쌍이 필요하고, 남은 길이 검증만 약 149 GPU-h로 64 GPU-h 상한을 넘는다.", contribution: "승: 같은 메모리·위치에서도 생성 이력이 남은 길이를 넘어 최적 KV/state 분할을 뒤집는다 / 패: 이 쌍·상한에서 반전 요구는 은퇴한다. 어느 쪽도 출시 레시피를 바꾸지 않으므로 증분이다", repair: "먼저 D-009 상한을 보일 것: E-0118 다중 상한 행에서 이력 또는 길이 조건 항목별 오라클이 고정 최선 셀보다 ≥ +3점인 상한이 있는지 CPU로 계산. 있으면 그 상한에서 이력 또는 길이 조건 온라인 분할 전환 방법을 PK, 최선 정적 셀과 같은 바이트로 겨루는 방법 질문으로 다시 낼 것", accept_if: "", design: ""}
- {id: "K3", verdict: REJECT, class: incremental, pattern: "peripheral", parent: "", missing: "", searched: "2026-12-14 재사용: 'bf16 recurrent state stochastic rounding Qwen3.5 KV cache quantization memory budget long reasoning after:2026-11-15'(1113), 'vLLM mamba_ssm_cache_dtype stochastic rounding bf16 SSM state Nemotron 3 verbosity'(1112), 'Lost in Rounding stochastic rounding recurrent state...'(1121); 2026-12-15 'arXiv 2610.15139 stochastic rounding recurrent state INT4'(1146); 신규 2026-12-15 웹: 'stochastic rounding bf16 recurrent state mixed precision heads KV cache quantization memory budget hybrid model'", nearest: "arXiv:2611.12127 Lost in Rounding (Qwen3.5-9B, bf16 SR로 70.8→85.6, KV 양자화·상한 없음); vLLM config/mamba enable_stochastic_rounding + arXiv:2604.12374 Nemotron 3 Super (운영 fp16 SR); arXiv:2609.38166 LeapQuant (Qwen3.5-9B에서 SR 효과 작음); 내부 E-0118 p3 ALL16 −5.8/−5.6 vs S20, E-0100", shown: "16비트 state의 RN 편향과 SR 해결책은 공개·운영 중이다. 같은 9B에서 두 논문이 상충한다", open: "4B, KV 양자화, 상한 아래에서 SR16 보호가 fp32 헤드 보호를 이기는지. 기존 구성 사이의 선택이다", reason: "제안된 선택지(SR16 헤드, fp32 헤드, E-0118 knapsack)가 모두 기존 구성이다. 결과는 상충하는 9B 문헌에 4B 데이터 점 하나를 보탤 뿐이다. 프롬프트 기준 '기존 구성 사이의 선택만으로는 증분'에 해당한다. 메커니즘(편향 μ²/(1−ā)² 대 분해능)은 K1의 μ 항과 같은 항인데, 여기서는 모델이 예측하는 헤드별 선택 없이 전체 결과 점수 하나로 읽는다. 또 기록에는 ALL16이 'all-fp16 heads + PW queue 26.79 MB'(HISTORY 305행)인데 후보는 bf16으로 다룬다. 결손이 fp16 RN에서 측정됐다면 bf16-SR 도전자는 결손과 다른 포맷이고, 분산이 약 8배 크다(가수부 7비트 대 10비트).", contribution: "승: 4B 공동 상한에서 SR16이 fp32 보호를 대체한다(Lost in Rounding의 응용) / 패: 4B 메뉴에서 16비트 state를 뺀다. 메인 학회 리뷰어는 증분으로 볼 것이다", repair: "SR16(측정된 결손과 같은 16비트 포맷, fp16이면 fp16-SR)을 K1 공동 비용 모델의 메뉴 원소로 넣을 것. SR이면 μ=0으로 두고, 모델이 헤드별로 'μ 항 우세 → SR16, σ 항 우세 → fp32'를 예측하게 할 것. 그 DP를 상한별 최선 정적 셀과 같은 바이트로 겨뤄, 예측된 헤드 분할이 맞는지를 이차 판독으로 볼 것. ALL16 포맷(fp16/bf16)을 기록에서 확정할 것", accept_if: "", design: ""}
```

```searches
searches:
- {query: "stochastic rounding bf16 recurrent state mixed precision heads KV cache quantization memory budget hybrid model", where: "web (arXiv)", hits: ["arXiv:2611.12127 Lost in Rounding", "arXiv:2609.39185 Low-Discrepancy Dither for Quantized Recurrent State Caches", "arXiv:2611.13545 Closing the BF16-FP16 Convergence Speed Gap in RL Post-Training with Stochastic Rounding"], open: "16비트 SR state와 KV 양자화를 하나의 상한 아래 함께 다룬 결과 없음. 2026-12-14 이후 신규 논문 없음"}
- {query: "horizon-dependent quantization cost recurrent state decay steady-state variance bit allocation KV cache long generation 2026", where: "web (arXiv)", hits: ["arXiv:2605.08317 RDKV", "arXiv:2602.02958 Quant VideoGen", "arXiv:2610.15324 TempoKV", "arXiv:2603.08727 ARKV", "arXiv:2604.04722"], open: "state 감쇠의 정상상태 분산을 생성 길이에 맞춰 늘린 비용을 KV와 함께 쓰는 할당 연구 없음"}
refs:
papers:
```

출처:
- [Lost in Rounding (arXiv:2611.12127)](https://arxiv.org/pdf/2611.12127)
- [Low-Discrepancy Dither (arXiv:2609.39185)](https://arxiv.org/pdf/2609.39185)
- [BF16-FP16 SR in RL (arXiv:2611.13545)](https://arxiv.org/pdf/2611.13545)
- [RDKV (arXiv:2605.08317)](https://arxiv.org/pdf/2605.08317)
- [Quant VideoGen (arXiv:2602.02958)](https://www.arxiv.org/abs/2602.02958)
- [TempoKV (arXiv:2610.15324)](https://arxiv.org/pdf/2610.15324)
- [ARKV (arXiv:2603.08727)](https://arxiv.org/pdf/2603.08727v1)
- [arXiv:2604.04722](https://arxiv.org/pdf/2604.04722)
