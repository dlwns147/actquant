# 재게이트 결과 (revise_1): K1, K3

두 후보 모두 이번 수정으로 제가 1차에서 든 이유는 해소됐습니다. 그래도 각각 막는 반론이 하나씩 남아, 둘 다 REJECT입니다. 다만 질문 가치는 중간(moderate)이고 남은 반론이 모두 시험 설계에 관한 것입니다. 그래서 둘 다 `accept_if`(팔·단위·실행을 늘리지 않는 정정)와 첫 시험 `design`을 채웠습니다.

## K1

**1차 반론 대응 여부**
- **(1) 환율 미지정: 해소.**
  - 제 1차 이유: "F_h/F_l 환율(JNT가 실패한 바로 그 항)의 산출 방법이 패킷에 없다"
  - 수정본: "F_h and F_l share one loss unit (nats²) … No parameter in either DP is fitted to any accuracy"
  - 따라서 D-005 위반과 Step 0의 순환 검사 문제가 없어졌습니다.
  - 이번 검색에서 같은 손실 기울기 가중을 state 쪽(GGA 2610.39931)과 KV 쪽(RateQuant 2605.06675)에서 각각 쓰는 것은 확인했습니다. 두 메모리를 한 척도에 올린 공개 결과는 없습니다. 새 부분은 여전히 생성 길이·편향 시간 인자이므로 신규성 판단은 그대로입니다.
- **(2) 바이트 분할 경쟁 설명: 원칙은 해소, 정의에서 새 결함이 생겼습니다.**
  - 수정본: "S@DP is an eligible static, so a DP that only moves bytes cannot WIN"
  - 문제는 S@DP 정의의 "uniform K3 KV"입니다(아래 새 반론 A).
- **(3) 장문 입력 관문: 해소.** WIN 조항에 HELMET json_kv와 RULER-hard 32K, LB > −1.5가 들어갔습니다.
- **(4) 검정력: 해소.** 선택이 다른 상한 수별로 0.52 / 0.80 / 0.93이 명시됐고, 1개 상한만 다르면 미결로 보고합니다.
- **Codex 반론 1–4와 선행 공격: 모두 반영됐습니다.**
  - 적격 정적 계획 전부를 같은 경로에서 돌립니다.
  - 생성 길이 판정에 대칭 2점 경계를 씁니다.
  - 전체 ρ로 조기 폐기하던 규칙을 없앴습니다.
  - 문제 단위로 묶어 구간을 냅니다.
  - 실패 시 폐기 범위를 두 비용식으로 한정합니다.
  - DP-T512+μ가 결정 실험의 arm이 됐습니다.
  - 제가 1차 design에 넣었던 "ρ > −0.7이면 종료"는 Codex 3이 옳습니다. 철회합니다.

**새 반론**
- **A. S@DP가 바이트 분할 대조가 아닙니다. 이번 수정이 만든 반론이며, 다른 것을 다 고쳐도 남는 유일한 차단 반론입니다.**
  - 수정본 조항: "S@DP is the E-0118 state knapsack … re-run at DP-T16K's state-byte budget with uniform K3 KV"
  - 16K에서 K3 KV는 6,656 B/token × 16,384 ≈ 109 MB로 고정됩니다.
  - 그런데 가설은 "DP-T16K moves bytes to slow-head state protection and away from 2-bit-read layers"라고 예측합니다.
  - DP의 KV 바이트가 109 MB와 다르면, S@DP의 state 바이트와 K3 KV를 합친 값이 DP의 분할과 다릅니다. 상한을 넘으면 PK fallback이 먼저 발동해 S@DP가 바이트 때문에 불리해집니다.
  - 그러면 분할만으로 이기는 DP가 S@DP를 +3 이상 이겨 WIN을 내고 DP가 출시됩니다. 정적 계획이 출시돼야 하는 경우를 뒤집는 것입니다.
  - S@DP는 DP-T16K 분할에만 정의돼 있어, 선두 DP가 DP-T512+μ일 때의 대조도 없습니다.
- **B. F_h 척도. 이번 수정이 만들었으며, 판정을 바꾸지는 않습니다.**
  - F_h를 "squared gradient … at the head's state readout"으로 정의하면서, σ²는 state 원소 단위입니다.
  - readout o = S·q이므로 같은 nats² 척도가 되려면 헤드별 E‖q‖² 인자가 필요합니다. 아니면 기울기를 S에 대해 직접 구해야 합니다.
  - 빠뜨려도 DP가 질 뿐이고, 폐기 범위가 "these two formulas"로 한정돼 있어 판정이 잘못 뒤집히지는 않습니다. 정정은 무료이므로 `accept_if`에 넣습니다.

## K3

**1차 반론 대응 여부**
- **포맷: 해소.** 수정본은 "ALL16 is a fp16 state … the challenger format is fp16, not bf16"이고 Step 0에서 저장된 설정으로 확인합니다. Nemotron 3 Super는 fp16 RN 편향을 SR이 고친다는 근거입니다(기록 1112행).
- **메커니즘을 점수 하나로 읽음: 해소.** SR−RN을 같은 헤드 배치에서 헤드별 평균오차 대 ā_h로 따로 진단합니다.
- **"기존 구성 사이의 선택"(제 1차 incremental 근거): 여전히 남아 있습니다.**
  - 결정 실험은 여전히 SR16/RN16 계획 대 기존 계획입니다.
  - DP 메뉴(step 2b)는 K1 채택을 조건으로 하는 선택 실행입니다.
- **가치 판단이 갈린 부분**
  - Codex는 strong으로 봤고, 근거는 다음과 같습니다: "공개된 9B 동일 폭 결과는 이 예산 교환을 결정하지 않는다."
  - 제가 든 결정 근거 Lost in Rounding(9B, bf16, KV 양자화·상한 없음)과 Nemotron 3 Super(fp16 SR, KV 압축·상한 없음)는 이 후보의 대상(4B W4 + KIVI, 상한 128/160 MB)도, 비교 대상(fp32 헤드 보호, 같은 state 바이트)도 다룹니다. 따라서 중복이라고 보일 수 없습니다.
  - SR16이 이기면 4B 공동 메뉴의 보호 방식이 바뀌고, 지면 16비트 선택지가 빠집니다. 어느 결과도 결정을 바꾸지 않는다고 보일 수도 없습니다.
  - 규칙에 따라 moderate로 올립니다(가치 통과).

**판정을 가르는 반론**
- **C. 반올림 방식 선택. 1차 원안에 이미 있었고 이번에 처음 제기합니다. 다른 것을 다 고쳐도 남는 유일한 차단 반론입니다.**
  - root_question이 "Which rounding mode ships"를 묻습니다. 그런데 같은 바이트·같은 서빙 비용의 공개 대안인 저불일치 디더(2609.39185)가 빠졌습니다. 이 디더는 ≤1.4B 모델 15개 KL 비교에서 SR보다 11–49% 좋았습니다(Codex 1차 인용).
  - 원안 secondary에 이미 이렇게 적혀 있었습니다: "Zero-byte dither (2609.39185) noted as a cheaper candidate, not tested." 수정본에서는 이 언급이 사라졌습니다.
  - 이대로면 SR이 통과했을 때 "SR ships"가 되는데, 디더를 골라야 하는 결과에서도 그렇게 됩니다. "출시할 비편향 방식" 결정을 뒤집는 반례입니다.
  - 팔을 추가하지 않고, 주장을 "비편향 16비트 보호 대 fp32 보호"로 좁히면 해결됩니다. 이 정정은 원래 field decision을 보존합니다.

```gate
gate:
- {id: "K1", verdict: REJECT, class: moderate, pattern: "", parent: "E-0128 (DP 탐색 PoC, estimand 없음; 비용식 항 미시험) / E-0121 p1 JNT", missing: "", searched: "2026-12-15 재사용: searches.jsonl 1142/1144/1147, 1차 게이트 웹 검색 'horizon-dependent quantization cost recurrent state decay steady-state variance bit allocation KV cache long generation 2026'; 신규 2026-12-15 웹(수정본이 더한 공통 손실 척도 F_h/F_l): 'Fisher gradient sensitivity common loss scale joint bit allocation KV cache and recurrent state hybrid model quantization'", nearest: "arXiv:2610.39931 GGA (제곱 기울기로 state 잔차 가중, state만); arXiv:2605.06675 RateQuant (기울기 민감도 KV 비트 할당, KV만); arXiv:2609.30950 (정상상태 항, NLL만); 내부 E-0121 p1 JNT, E-0118 p5-p7, E-0128 p3", shown: "기울기 에너지 가중은 state와 KV에서 각각 공개됨. 두 메모리를 한 손실 척도에 놓고 감쇠·편향 시간 인자로 생성 길이 비용을 매긴 공동 DP는 없음", open: "생성 길이 또는 편향으로 가격을 매긴 공동 DP가 같은 분할의 정적 계획을 포함한 최강 정적 arm을 ≥3점 이기는지, 그리고 외삽이 2점 이상 값어치가 있는지", reason: "1차 반론 4개(환율 미지정, 분할 진단 부재, 장문 입력 관문 부재, 검정력)와 Codex 반론 1-4, 선행 공격은 모두 해소됨. 이번 수정이 만든 차단 반론 하나: S@DP가 'uniform K3 KV'로 정의돼 KV가 16K에서 약 109 MB에 고정됨. 가설대로 DP-T16K가 KV 바이트를 state로 옮기면 S@DP는 DP와 다른 분할이 되고 fallback이 먼저 걸려 불리해짐. 그러면 분할만으로 이긴 DP가 S@DP를 +3 이기고 출시됨(정적 출시 결정이 뒤집힘). 또 S@DP는 DP-T16K 분할에만 있어 선두가 DP-T512+μ일 때 대조가 없음. 비차단(이번 수정이 만듦): F_h를 readout 기울기로 정하면 σ²(state 원소 단위)와 같은 척도가 되려면 E‖q‖² 인자가 필요함", contribution: "승: 감쇠·편향 시간 인자와 공통 손실 척도로 매긴 단위 비용으로 한 번 탐색한 공동 DP가 W4 hybrid 장문 추론에서 같은 바이트 분할의 정적 계획까지 ≥3점 이기며, 생성 길이 외삽의 필요 여부가 2점 경계로 판정됨 / 패: 이 두 비용식은 96-160 MB, Qwen3.5-4B, MATH 16K에서 DP 구동 비용으로 폐기되고 정적 셀(또는 같은 분할 정적 계획)이 출시됨", repair: "", accept_if: "S@DP는 결정 실험에 들어가는 각 DP(선두 DP와, 계획이 다를 경우 DP-T512+μ)마다 상한별로 Step 0 CPU에서 정의한다. KV는 그 DP의 KV 바이트를 넘지 않는 가장 큰 정수 폭의 uniform KIVI g128로 두고, 상한의 나머지 바이트는 모두 E-0118 state knapsack(fp32 헤드 선택지)에 준다. 총바이트는 DP와 1% 이내(D-056)여야 하며 'uniform K3' 고정 정의는 삭제한다. F_h는 헤드 state S에 대한 제곱 기울기로 정의한다(또는 readout 제곱 기울기에 E‖q‖²를 곱한다). 그래서 σ², μ² 항과 KV 항이 같은 nats 척도가 되게 한다.", design: "decision: 단위 보정 공동 DP를 출시할지, 상한별 정적 셀(같은 분할 정적 포함)을 출시할지, 그리고 단위 비용에 생성 길이 인자가 필요한지; rival / controls: K3-fp32, S20, S30, K3×S20, 위 정의의 S@DP(DP별), JNT 비용 DP, SM(DP-T16K 분할 강제 짧은 비용 DP, 진단), DP-T512+μ; contrast: Step 0 CPU(+1.2 GPU-h 보정)로 전 계획 고정, 120 개발 문제 × 3 seed × 96/128/160 MB, E125_FQ 경로, 중복 계획은 1회, 문제 단위 묶음; 선두 DP 대 PK 장문 입력(HELMET json_kv 16K/32K, RULER-hard 32K); cost: Step 0 약 1.2 + 개발 약 18-29 + 장문 입력 약 2 GPU-h, gs15와 Slurm 병렬로 하루 안; go if: 한 DP가 최강 적격 정적(S@DP 포함) 대비 pooled 점추정 ≥ +3, −2 아래인 상한 없음, 장문 입력 LB > −1.5 → 수정본 sizing rule대로 Step 2(N < 300이면 PI 요청); retire if: 두 DP 모두 pooled 95% UB < +3 → 두 비용식만 이 범위에서 폐기; in between: 개발 공분산으로 Step 2 크기를 정하고 64 GPU-h에 들면 실행, 아니면 보류. 판독: DP − S@DP의 UB < +3이면 이득은 분할이고 S@DP 출시, DP-T16K − SM ≤ 1이면 생성 길이 가격 주장 기각"}
- {id: "K3", verdict: REJECT, class: moderate, pattern: "", parent: "", missing: "", searched: "2026-12-14/15 재사용: searches.jsonl 1112(vLLM/Nemotron fp16 SR), 1113, 1121, 1146, 621(저불일치 디더); 1차 게이트 웹 'stochastic rounding bf16 recurrent state mixed precision heads KV cache quantization memory budget hybrid model'. 수정본이 더한 것은 fp16 포맷과 DP 메뉴 원소뿐이고 둘 다 기존 검색이 다룸. 신규 검색 없음", nearest: "arXiv:2611.12127 Lost in Rounding (9B bf16 SR 70.8→85.6, 상한·KV 양자화 없음); arXiv:2604.12374 Nemotron 3 Super + vLLM enable_stochastic_rounding (fp16 SR 운영, KV 압축·상한 없음); arXiv:2609.39185 저불일치 디더 (≤1.4B, KL에서 SR보다 11-49% 우수, 장문 정답률 없음); 내부 E-0118 p3 ALL16(fp16 RN) −5.8/−5.6 vs S20, E-0121 p1 K3-fp32", shown: "16비트 RN 편향과 SR 해결은 bf16(9B)과 fp16(Nemotron)에서 상한 없이 공개됨", open: "4B W4 + KIVI 공동 상한 128/160 MB에서, 같은 state 바이트를 비편향 fp16 보호로 넓게 쓰는 것이 최선 fp32 보호와 K3-fp32/K3×S20을 ≥3점 이기는지", reason: "포맷(fp16 확정)과 단일 점수로 메커니즘을 읽는 문제는 해소됨. Codex 반론(SR/RN 독립 판정, RN 단독 통과, 혼합안과 fp32 제거 구분, K3-fp32·K3×S20 포함, 공분산 정지 규칙)과 선행 공격(S30 at 160)도 모두 해소됨. 가치: Codex의 '9B 동일 폭 결과는 이 예산 교환을 결정하지 않는다'에 대해 중복도 '결정 불변'도 보일 수 없으므로 moderate. 차단 반론 하나(원안에 이미 있었고 이번에 처음 제기): root_question이 'Which rounding mode ships'를 묻는데, 같은 바이트의 공개 대안 저불일치 디더(2609.39185)가 빠짐. 원안 secondary 'Zero-byte dither … noted as a cheaper candidate, not tested'가 이미 노출했고 수정본은 이를 삭제함. SR이 통과하면 디더를 골라야 하는 결과에서도 'SR ships'가 됨", contribution: "승: W4 hybrid 공동 상한에서 비편향 fp16 state 보호가 fp32 헤드 보호를 대체해 같은 state 바이트로 ≥3점 높임(state 비용항에 반올림 방식 변수 필요) / 패: 시험한 16비트 보호안은 4B 메뉴의 128/160 MB에서 빠지고 fp32 보호가 유지됨", repair: "", accept_if: "출시·주장 문구를 '비편향 16비트 보호(SR을 대표로 시험) 대 fp32 보호 및 RN16'으로 좁힌다. SR 통과 시 출시 문구는 '비편향 fp16 보호(SR 구현)'로 하고, SR과 저불일치 디더(arXiv:2609.39185) 중 어느 비편향 방식이 나은지는 미결정으로 secondary에 명시한다. 'Which rounding mode ships'는 'SR16 대 RN16'으로 한정한다.", design: "decision: 공동 상한 아래 state 보호를 fp32 헤드로 할지 비편향 fp16 헤드로 넓게 할지; rival / controls: S20, S30, K3-fp32, K3×S20(최선 기존안), SB20/SB30-RN, ALL16-RN(분해능·폭 설명), ALL16-SR(fp32 제거 주장), 느린 헤드 절반 SR(진단); contrast: Step 0 CPU 바이트 장부와 fp16 확인, 1문제 해시 SR 단계별 시드 검증 후, 120 개발 문제 × 3 seed × 128/160 MB, E125_FQ 경로, 문제 단위 묶음; cost: 22 arm-cap × 0.6-1.0 ≈ 13-22 GPU-h, 하루 안; go if: 어떤 16비트 후보가 상한별 최선 기존안 대비 pooled 점추정 ≥ +3, 각 상한 ≥ +1 → 550 fresh 문제 결정 실험(약 27.6 GPU-h); retire if: 모든 후보의 개발 pooled 95% UB < +3 → 시험한 16비트 보호안은 두 상한에서 메뉴 제외; in between: 개발 공분산으로 반폭을 계산해 결정 실험이 반폭 ≤ 2.0에 들면 실행, 아니면 보류. 판독: 같은 배치에서 SR−RN과 헤드별 평균오차 대 ā_h, SR이 평균오차를 줄이지 않으면 편향 설명 불채택"}
```

```searches
searches:
- {query: "Fisher gradient sensitivity common loss scale joint bit allocation KV cache and recurrent state hybrid model quantization", where: "web (arXiv/alphaXiv)", hits: ["arXiv:2605.06675 RateQuant: Optimal Mixed-Precision KV Cache Quantization via Rate-Distortion Theory", "arXiv:2610.39931 Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", "arXiv:2611.10511 Argus: Preserving Accuracy in 1-Bit KV Caches with Fisher-Guided Anchors", "arXiv:2609.24298 KV-COBRA", "arXiv:2506.08018 KVmix", "arXiv:2608.14191 KV Cache Compression Through the Lens of Transform Coding", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization"], open: "KV와 recurrent state를 하나의 기울기 손실 척도에서 공동 할당하고 감쇠·생성 길이 인자를 넣은 결과 없음"}
refs:
papers:
```

출처:
- [RateQuant (arXiv:2605.06675)](https://arxiv.org/pdf/2605.06675)
- [GGA + Pure-Write (arXiv:2610.39931)](https://arxiv.org/pdf/2610.39931)
- [Argus (arXiv:2611.10511)](https://arxiv.org/pdf/2611.10511)
- [KV-COBRA (arXiv:2609.24298)](https://arxiv.org/pdf/2609.24298)
- [KVmix (arXiv:2506.08018)](https://arxiv.org/pdf/2506.08018)
- [Transform Coding KV (arXiv:2608.14191)](https://arxiv.org/pdf/2608.14191)
- [Joint KV/State Quantization (arXiv:2611.38968)](https://arxiv.org/pdf/2611.38968)
- [RDKV (arXiv:2605.08317)](https://arxiv.org/pdf/2605.08317)
