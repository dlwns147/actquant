| 후보 | 판정 | 연구 가치 | 핵심 이유 |
|---|---|---|---|
| K1 | REJECT | incremental | 상한별 공동 검색을 철회하면서 기존 고정 배분 중 하나를 선택하는 문제로 축소됐다. |
| K2 | PARK | strong | 기존 비교군 누락은 해소됐다. 실제 패킹 환경에서 재구성이 비용 조건을 만족하는지 확인해야 한다. |

## K1 — 고정 상태 배분

**기존 반론에 대한 수정은 상당 부분 유효하다.** 다만 수정 과정에서 연구 질문 자체가 달라졌다.

| 이전 반론 | 수정 조항 | 판단 |
|---|---|---|
| “고정 S20이 더 좋은 상황에서도 승리할 수 있다” | “S* (static) and the table are both arms” | 기존 반례 해소. 상한별 검색의 우월성 주장을 철회했다. |
| “KILL도 검색이 PK와 비슷하더라도 S20이나 SPK가 PK보다 좋을 가능성을 배제하지 못한다” | “KILL is stated on the S* contrast” | 미해소. S*가 S20이라는 보장이 없다. |
| HybridQuant 잔차 비용 | “its fp32 residual … about 25.2 MB” | 부분 해소. 잔차 정밀도와 비용이 일치하지 않는다. |
| D-009 사후 최대 이득 | “+2.2 pt … 0.0 at 112/128/144 MB” | 부분 해소. 실제 판정 상한인 96MB가 빠졌고 144MB의 S30 차이도 수정안 내부에서 상충한다. |
| MATH를 이용한 선택과 미지의 출력 길이 | “No MATH label or MATH dev trace enters selection” | 해소. 요청 시점에는 상한만 사용한다. |
| 정밀도와 비용 | “Step 0 measures the cap-averaged SD” | 계산 계획은 개선됐다. 측정값은 아직 없고 개발 상한과 판정 상한도 다르다. |
| ZebraLogic, HELMET/RULER-hard 누락 | “added as guardrail clauses of WIN” | 해소. |

### 결정적인 반론

**[created by this revision] 연구 기여의 축소**

수정안은 직접 “the per-cap searched table is retired”와 “NEW QUESTION (static plan vs KV-first)”라고 명시했다.

E-0118 p5에서 이미 S20과 PK의 비교가 있다. 112/128/144/160MB에서 각각 +12.5/+9.4/+5.6/+5.0%p다. 논문의 GGA는 헤드별 비용을 이용한 고정 정밀도 배분을 제시했고, 내부에서는 해당 배분과 progressive KV를 결합한 여러 상태 예산도 측정했다.

수정안의 새로운 부분은 비벤치마크 장문 점수로 여섯 기존 설정 중 하나를 고르는 것이다. 그러나 그 선택 절차가 기존 고정 S20보다 나아야 한다는 조건은 없다. S*가 S20으로 결정되면 기존에 측정한 방법의 확대 비교만으로 WIN이 가능하다.

따라서 원래의 강한 질문이었던 **상한별 공동 검색을 도입할 것인가**에 답하지 못한다. 고정 배분 선택이라는 실무 결정은 남지만, 현재 제안 규칙에서 요구하는 새로운 방법의 기여에는 미달한다.

**이 반론 하나만으로도 채택을 막는다.**

### 추가로 남은 판정 문제

- **[still open]** “PK (KV-first) stands, and the state-plan line is retired”는 S* 하나의 실패로 전체 상태 배분을 퇴출한다. 예를 들어 PK 70%, S* 71%, SPK 76%라면 S*의 상한이 +3%p 미만이어도 SPK를 선택해야 한다.
- **[created by this revision]** “Per-cap contrasts are secondary reads”는 D-004와 충돌한다. 상한별 차이가 +12/+6/−6%p라면 평균 +4%p로 승리하면서 160MB에 열등한 설정을 배포할 수 있다.
- **[created by this revision]** “S15 − S* lower bound > -2 pt”는 S15가 S* 자체와 동일할 수 있다는 점과 다른 승리 조항의 우선순위를 해결하지 않는다. S15의 비용 우위도 실제로 채택할 S*에 따라 달라진다.
- **[created by this revision]** [HybridQuant §4.3](https://arxiv.org/html/2611.38968v1)은 잔차 비용을 상태 원소당 16비트로 명시한다. FP32 상태가 50.33MB라면 FP32 잔차 역시 50.33MB다. 25.2MB를 적용하려면 논문의 16비트 잔차를 구현해야 한다. 이 차이는 HQ-EF의 상한별 적격성과 확보 가능한 KV 길이를 바꾼다.

수정안의 계산대로 400문항에서 예상 비용은 약 36–42 GPU-h다. 600문항으로 늘리면 동일한 가정에서 약 49–58 GPU-h다. 이를 근거로 64 GPU-h 초과를 선언할 수는 없다.

## K2 — KV 압축 시점의 활성 상태 재구성

**기존 기각 사유는 해소됐다.** 연구 질문과 결정적인 비교 대상도 유지됐다.

| 이전 반론 | 수정 조항 | 판단 |
|---|---|---|
| “PM-KVQ의 블록별 KV 배분과 상한별 최선의 고정 KV×상태 조합은 빠져 있다” | “Full PM-KVQ … separately full PM-KVQ with the best cap-sized mixed state” 및 “The best static KIVI g128 KV × state pair” | 해소 |
| 더 좋은 지속 배분이 있어도 재구성 채택 가능 | “every simultaneous 95% lower bound exceeds +3 points” | 해소 |
| Tail-Replay의 저장 은닉값과 입력 차이 | “starting each GDN recurrence and short-convolution history at zero” 및 “Recompute the hidden stream layer by layer” | 해소 |
| 독립 문항 수와 불일치율 미확인 | “verify the fresh item count and estimate paired discordance” | 측정 필요 |
| 실제 처리량과 전체 비용 미확인 | “Measure packed throughput … with 6,000 generated tok/s required” | 측정 필요 |

이전 반례에서 재구성 80/89%, PM-KVQ 혼합 상태 81/90%라면 두 상한 모두 −1%p다. 수정된 WIN은 이 경우 재구성을 채택하지 않는다.

[PM-KVQ §3 및 부록 C.7](https://arxiv.org/html/2505.18610v2)과 [공식 구현](https://github.com/thu-nics/PM-KVQ)을 확인했다. 수정안에 포함된 점진적 압축, 블록별 최종 폭 배분, 위치 보간 보정은 실제 방법의 핵심 구성과 일치한다. 공개된 dense 모델 결과는 이번 하이브리드의 적격 비용을 확정하지 않는다.

[Tail-Replay §3](https://arxiv.org/html/2608.30310v2)은 저장한 attention 출력 은닉값을 사용한다. [ReplaySSM의 GDN 부록](https://arxiv.org/html/2610.13778v1)은 고정밀 체크포인트와 원래 입력으로 보정값을 다시 계산한다. 두 방법 모두 이번 요청의 압축 KV와 토큰 ID만 이용하는 일회성 재구성의 정확도와 비용을 결정하지 않는다.

### 남은 단일 차단 조건

**[still open] 두 상한에서 재구성이 실제 서비스 비용 조건을 만족하는가.**

이전 판단의 “목표 처리량 미달 기록이며 새 방법의 불가능성 증명은 아니다”는 여전히 유효하다. 수정안은 실제 전환 지연과 중첩 버퍼를 측정하도록 고쳤지만 결과는 아직 없다.

최초 한 요청의 전환 측정부터 시작해 제안된 최대 64개 개발 요청에서 다음을 동시에 확인하면 된다.

- 112/160MB에서 기존 상태와 새 상태가 겹치는 순간까지 포함한 최고 메모리
- 첫 KV 강등 시 실제 토큰 간 지연
- 동일 배치 및 부하에서 GPU당 6,000 tok/s 충족 여부

두 상한 모두 통과하면 비교군 구현의 적격성, 독립 문항 수와 짝지은 불일치율을 확인해 본실험 규모를 확정한다. 하나라도 실패하면 현재의 512토큰 재구성 구현을 서비스 후보에서 제외한다. 정확도 가설을 기각하는 근거로 사용하지 않는다.

정밀도 계산은 수정안과 일치한다.

| 조건 | 예상값 |
|---|---:|
| 14개 비교, 불일치율 20%, 2,000문항 | 동시 반폭 2.91%p |
| +3%p 하한을 넘기 위한 관측 이득 | 약 5.91%p |
| 반폭 2.5%p에 필요한 문항 수 | 약 2,710개 |
| 2,000문항, 8개 방법, 2개 상한, 6,000 tok/s | 24.3 GPU-h |
| 2,710문항, 동일 조건 | 32.9 GPU-h |

실제 문항별 불일치율과 잔여 문항 수는 `missing in packet`이다. 현재 자료로 정밀도 부족을 확정할 수 없다.

```gate
gate:
- id: K1
  verdict: REJECT
  class: incremental
  pattern: remeasure
  parent: ""
  missing: ""
  searched: "2026-12-14 기존 검색 재사용 — hybrid recurrent state KV cache joint allocation, precision history, Qwen3.5, long decode / Gated DeltaNet joint KV state allocation trace divergence JSD per head long decode December 2026. 수정 추가 검색 — Gated DeltaNet FP32 mixed precision heads static allocation shared KV budget long reasoning fixed plan JSD Qwen3.5 2026. HybridQuant §4.3의 잔차 정밀도 재확인. 기존 HISTORY, experiments/index, claims_index, graveyard, outcomes, literature 검색 결과 재사용."
  nearest: "arXiv:2611.38968 §§4.3–4.4, 8 https://arxiv.org/html/2611.38968v1 ; arXiv:2610.39931 §4.2.3, Tables 7–8 https://arxiv.org/html/2610.39931v1 ; C-0163/G-0171 E-0097 audited kill, E-0118 p5/p6 미검토 탐색, E-0121 p1 진행 중."
  shown: "GGA+PW는 4B 일곱 추론 과제에서 상태당 5.784비트로 69.83%, STEP+PW는 5.790비트로 63.67%였다. E-0118 p5는 120문항×3시드에서 S20과 PK를 직접 비교해 112/128/144/160MB에서 +12.5/+9.4/+5.6/+5.0%p를 관찰했다. p6은 기존 설정의 장문 JSD 순위를 관찰했다. HybridQuant는 활성 잔차를 원소당 16비트로 계산한다. 기존 연구는 이번 전체 경쟁군의 독립 판정을 확정하지 않았다."
  open: "비벤치마크 점수로 선택한 하나의 기존 상태 배분이 새 문항에서 발표 방법보다 좋은지 남아 있다. 상한별 공동 선택의 채택 여부는 수정안이 주된 질문에서 철회했다."
  reason: "[created by this revision, 단독 차단] 'the per-cap searched table is retired'로 질문이 변경됐다. 'Build candidates S in {9, 15, 20, 25, 30, 40} MB'에서 기존 S20을 골라도 이미 관찰한 고정 배분의 확대 비교만으로 WIN이 가능하다. 선택 방법이 기존 S20보다 나은 판단을 내릴 필요가 없다. [still open] 'PK stands, and the state-plan line is retired'는 PK 70%, S* 71%, SPK 76%에서 잘못된 PK 유지를 허용한다. [created by this revision] 'Per-cap contrasts are secondary reads'는 상한별 +12/+6/−6%p에서 평균 승리로 열등한 160MB 배분을 채택하게 한다. 'fp32 residual'과 25.2MB는 양립할 수 없다. FP32라면 50.33MB다. 기존 MATH 선택 의존 및 요청 시점 길이 문제와 보조 과제 누락은 해소됐다. 사후 최대 이득은 96MB가 없고 144MB의 보고가 상충한다. 실제 문항별 정밀도는 missing in packet이며 비용 초과를 기각 근거로 사용하지 않았다."
  contribution: "성공하면 기존 고정 상태 배분 중 어떤 설정을 채택할지 정할 수 있다. 실패하면 선택된 설정을 제외할 수 있다. 기존 고정 배분을 넘어서는 공동 검색법의 채택 또는 퇴출은 결정하지 못한다."
  repair: "기존에 측정한 고정 배분을 선택하는 것 이상의 방법적 예측을 복원하고 그 예측이 가장 강한 기존 고정 배분보다 나은 결정을 만드는지 직접 판정하라. 상한별 열등한 배포를 차단하고 선택 실패와 상태 배분 전체의 실패를 분리하라. HQ-EF는 논문의 16비트 잔차 비용을 적용하라."
  accept_if: ""
  design: ""
- id: K2
  verdict: PARK
  class: strong
  pattern: ""
  parent: ""
  missing: "두 상한에서 토큰 ID 기반 512토큰 재구성이 실제 패킹 환경의 서비스 비용 조건을 충족하는지 확인해야 한다. 한 요청으로 전환을 점검한 뒤 최대 64개 비판정 요청에서 중첩 최고 바이트, 전환 시 토큰 간 지연, 동일 부하의 6,000 tok/s를 함께 측정한다. 기존 상태 경로는 CHARTER 기준 3.5–3.8K이며 새 구현의 측정값은 없다. 두 상한 통과 시 적격 비교군과 문항별 불일치율로 64 GPU-h 내 판정 규모를 확정한다. 실패 시 현 재구성 구현의 배포 시험을 중단하고 정확도 결론은 유보한다."
  searched: "2026-12-14 기존 검색 재사용 — arxiv Gated DeltaNet replay recurrent state quantization checkpoint precision suffix ReplaySSM delayed write PACE dynamic KV December 2026 after:2026-12-09 / Gated DeltaNet suffix reconstruction quantized KV mid decode state refresh after:2026-12-13. 수정 추가 검색 — PM-KVQ Gated DeltaNet mixed recurrent state hybrid port Qwen3.5 quantization 2026. PM-KVQ v2 §3, Appendix C.7 및 공식 구현 확인. 기존 HISTORY, experiments/index, claims_index, graveyard, outcomes, literature 검색 결과 재사용."
  nearest: "arXiv:2608.30310v2 §3 식 2 및 Table 1 https://arxiv.org/html/2608.30310v2 ; arXiv:2610.13778 Algorithm 4 및 GDN 부록 식 8 https://arxiv.org/html/2610.13778v1 ; arXiv:2505.18610v2 §§3.1–3.4, C.7 https://arxiv.org/html/2505.18610v2 ; https://github.com/thu-nics/PM-KVQ ; E-0111 kill(미검토), E-0118 p5 미검토 탐색, E-0121 p1 진행 중."
  shown: "Tail-Replay는 저장한 원래 attention 출력 은닉값과 정확한 KV로 4B의 5% 재생에서 LongBench 98.9%, RULER 99.9%의 상대 성능을 유지했다. ReplaySSM은 고정밀 체크포인트와 원래 입력을 보유한다. PM-KVQ는 70B AIME-2024의 2비트 목표에서 64.79%, KIVI 51.88%였다. E-0111의 단순 전환은 PK 대비 +0.4%p [−2.0,+2.8]였다. E-0118의 지속 배분은 112MB S20 73.9%, 160MB S30 83.1%였다. 이 결과들은 압축 KV와 토큰으로 활성 상태를 재구성하는 이번 비교를 결정하지 않는다."
  open: "112MB와 160MB 모두에서 일시적 메모리를 사용한 활성 상태 재구성이 최고 메모리와 서비스 비용을 지키면서 최선의 지속 배분을 3%p 넘게 이기는가."
  reason: "이전의 'PM-KVQ의 블록별 KV 배분과 상한별 최선의 고정 KV×상태 조합은 빠져 있다'는 반론은 'Full PM-KVQ ... separately full PM-KVQ with the best cap-sized mixed state'와 'The best static KIVI g128 KV × state pair'로 해소됐다. 이전 반례인 재구성 80/89%, PM-KVQ 혼합 상태 81/90%는 모든 비교의 동시 하한을 요구하는 새 WIN에서 탈락한다. 초기 상태 및 합성곱 이력, 압축 KV의 인과적 읽기, 재생 실패 요청 처리도 고정됐다. [still open, 단독 차단] 실제 전환 최고 비용과 처리량은 미측정이다. 나머지 산정은 불일치율 20% 가정에서 2,000문항 반폭 2.91%p, 2,710문항 반폭 2.5%p, 8개 방법의 적격 처리량 기준 각각 24.3/32.9 GPU-h다. 독립 문항 수와 실측 불일치율은 missing in packet이다. 현재 기록은 이 한도가 달성 불가능함을 보이지 않는다."
  contribution: "성공하면 하이브리드 서빙에서 KV 압축으로 확보한 메모리를 활성 상태의 일회성 복원에 사용하는 방법을 채택할 수 있다. 유효한 실패는 Qwen3.5-4B W4의 해당 두 상한에서 지속 배분을 대체하는 512토큰 재구성 방식을 퇴출한다."
  repair: "기존에 제안한 패킹 전환 측정으로 적격성을 확인하고, 발표 방법의 충실한 구현과 독립 문항 수, 비교군별 불일치율 및 전체 비용을 확인한 뒤 판정한다."
  accept_if: ""
  design: ""
```

```searches
searches:
- query: "Gated DeltaNet FP32 mixed precision heads static allocation shared KV budget long reasoning fixed plan JSD Qwen3.5 2026"
  where: "Web, arXiv"
  hits: ["arXiv:2612.02307 Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"]
  open: "기존 고정 배분 대비 비벤치마크 장문 점수 선택의 추가 가치."
- query: "PM-KVQ Gated DeltaNet mixed recurrent state hybrid port Qwen3.5 quantization 2026"
  where: "Web, arXiv v2, official GitHub"
  hits: ["arXiv:2505.18610 PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs", "thu-nics/PM-KVQ"]
  open: "Qwen3.5-4B W4에서 활성 상태와 결합한 패킹 비용 및 112/160MB 재구성 대비 정확도."
refs: []
papers: []
```