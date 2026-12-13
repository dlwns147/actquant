**K2 — REJECT / strong / 설계 경로 유지**

다른 심사자의 반론을 검토한 결과, 연구 가치에 대한 판단은 유지하고 실행 판정은 PARK에서 REJECT로 변경합니다. 지난 심사에서 제가 자연적으로 일치하는 경로의 비율을 전체 정책의 개선 상한으로 인정한 것이 잘못이었습니다.

## 1. 연구 가치에 대한 이견

다른 심사자가 지목한 결정은 다음과 같습니다.

> “the state abstraction of a schedule search that does not exist yet”

근거로 제시한 결과는 다음과 같습니다.

> “E-0111 recipe oracle -0.002 vs PK; the widen-back path class (LS then PK) scored 55.3 vs 60.3”

이 결과가 K2의 결정을 이미 내렸는지 비교했습니다.

| 근거 | 이미 확인된 결과 | K2에서 여전히 열린 부분 |
|---|---|---|
| E-0111 | 기존 전체 일정 사이의 선택 이득 −0.2%p, 결합 일정 −5.0%p | 중간 상태 전환 이력을 이용한 후속 배분과 공통 후속 배분의 차이 |
| [StateTier §3.1](https://arxiv.org/html/2612.07603v2) | 실행 상태를 반복해서 반올림하면 오차가 누적됨 | 이력을 보존하는 탐색의 정확도 이득 |
| [ReplaySSM §7.4](https://arxiv.org/html/2610.13778v1) | 4B에서 128K PG-19 고정 텍스트의 KL이 0.136에서 0.0038로 감소 | 16K 자유 생성에서 동일 메모리의 이력별 배분 효과 |
| [StateCake §6.4](https://arxiv.org/html/2612.14411v1) | 분기 상태 저장 메모리 5.8배 절감 | 분기별로 서로 다른 정밀도를 선택할 가치 |

특히 E-0111의 기존 일정 선택 결과는 새로운 후속 선택까지 포함한 탐색 공간의 상한이 아닙니다. 또한 제공된 `experiments/index.md`에서 E-0111의 상태는 `closed kill (audit pass)`입니다. 다른 심사자의 `running` 표기와 구분해야 합니다. −0.2%p 수치는 이번 반론에서 인용된 값으로 사용했습니다.

**가치 기각 근거는 성립하지 않습니다.** 향후 공동 배분 탐색에서 어떤 정보를 보존해야 하는지는 실제 연구 선택입니다. 이력 보존이 같은 탐색 비용으로 최강의 기존 방법보다 두 예산 모두에서 3%p 이상 개선한다면 탐색 구조를 바꿀 근거가 됩니다. 반대로 유효한 패배는 해당 전환 이력을 관리하는 비용을 줄일 근거가 됩니다.

## 2. 설계 반론은 타당합니다

### `present earlier, first raised now` — 동일 토큰 일치율은 정책 이득의 상한이 아닙니다

기존 수정안에는 이미 다음 두 문장이 있었습니다.

> “It conditions the compiled choice on the preceding codec transition, recorded during decoding.”

> “Use measured fork coverage to bound the possible end-to-end gain.”

첫 번째 문장의 정책은 자기 경로의 전환 기록만 있으면 동작합니다. 다른 경로에서 같은 토큰이 생성됐는지를 확인하지 않습니다.

지난 심사에서 제가 사용한 식은 다음과 같습니다.

\[
\Delta_{\mathrm{전체}}\le P(\text{두 경로의 토큰 일치})
\]

이 식은 **일치하지 않은 모든 요청에서 두 정책의 행동과 결과가 동일하다**는 추가 조건이 있어야 성립합니다. K2에는 이 조건이 없습니다.

다음은 가능한 반례입니다. 두 이력이 실제 요청에서 각각 절반씩 나타나며 공통 방법은 현재 형식만으로 선택한다고 가정합니다.

| 실제 전환 이력 | 상태 보호 | KV 보호 |
|---|---:|---:|
| FP32 유지 | 72% | 60% |
| GGA+PW 후 FP32 복귀 | 60% | 72% |

- 최선의 공통 선택은 66%입니다.
- 이력별 선택은 72%입니다.
- 이득은 6%p입니다.
- 두 경로의 완전한 토큰열 일치율은 0%일 수 있습니다.

세 번째 공통 방법도 66% 이하라고 가정하면 반례가 유지됩니다. 현재 규칙은 이러한 방법을 200문항 선별 단계에서 폐기할 수 있습니다.

**다른 반론을 모두 해결해도 이 문제가 단독으로 실험 진행을 막습니다.** 선별 측정값이 연구 방법의 가능성을 잘못 판정하기 때문입니다.

### 나머지 반론에 대한 판단

- **생존 경로의 선택 편향** — 타당합니다. 같은 토큰을 유지한 경로만 선별하면 압축으로 토큰이 달라진 요청이 제외됩니다. 다만 편향의 방향이 항상 영점 쪽이라는 보장은 없습니다.
- **E-0111의 낮은 이득과 결합 일정의 패배** — 강한 부정적 선행 증거입니다. 다른 후속 선택까지 포함한 정책의 불가능성을 증명하지는 않습니다.
- **최소 5.8%p 개선 필요** — 1,200개 독립 문제, 불일치율 15%, 단측 동시 비교 8개라는 가정에서 타당한 계획값입니다. 실제 관측 분산에 따라 달라지므로 6%p를 새로운 고정 폐기 기준으로 만들 필요는 없습니다.
- **단조롭게 증가하는 KV와 상태 복귀 비용** — 실제 전환 시점별 바이트 계산에 포함해야 합니다. GGA+PW에서 FP32로 복귀할 때 약 41.2 MB의 추가 상태 공간이 필요합니다. 이 공간을 확보할 방법과 그때의 KV 손실이 후속 선택의 가치를 결정합니다.
- **이력 비교를 보조 분석으로 내리자는 제안** — 채택하지 않습니다. 이력 보존이 필요한지가 원래 연구 질문입니다. 이력 정보를 제외한 동일 탐색과의 비교를 유지해야 그 질문에 답할 수 있습니다.

수정안은 이번 회차가 마지막 수정이라고 명시하지 않았고, 필요한 수정은 적격 경로 정의와 사전 상한 계산을 변경합니다. 따라서 `accept_if`는 비워 두고 `design`을 작성합니다.

```gate
gate:
- id: "K2"
  verdict: REJECT
  class: strong
  pattern: "cannot-fail"
  parent: ""
  missing: ""
  searched: "2026-12-14 이전 검색 재사용: Qwen3.5 fixed generated prefix KV patching and continuation, StateTier running-state versus checkpoint compression matched reasoning controls, hybrid LLM KV cache transplantation history dependent policy precision allocation crossover state compression, StateCake hybrid decode path merging history aware search joint KV compression recurrent states precision fork serving December 2026. 이번 가치 이견의 추가 인용 검증: ReplaySSM NVIDIA recurrent quantization Qwen3.5 state replay accuracy 128k, arXiv:2610.13778v1 §7.4 및 NVIDIA 기술 문서 그림 6 확인. 이전에 확인한 E-0070/0079/0082/0111/0117/0118/0119/0120, G-0170 기록 재사용."
  nearest: "ReplaySSM arXiv:2610.13778v1 §7.4, StateTier arXiv:2612.07603v2 §§3.1,5.2, StateCake arXiv:2612.14411v1 §6.4, Stage-Replay arXiv:2607.28495 §4. E-0111 closed kill audit pass, C-0154 E-0070 audited hold, E-0082 method route closed, E-0079/G-0170 graveyard, E-0117 retired, E-0118 탐색 결과."
  shown: "다른 심사자의 결정 인용은 'the state abstraction of a schedule search that does not exist yet'이고 근거는 'E-0111 recipe oracle -0.002 vs PK; the widen-back path class (LS then PK) scored 55.3 vs 60.3'이다. 해당 심사자가 제시한 기존 전체 일정 선택 결과 −0.2%p [−1.2,+1.0]와 결합 일정 −5.0%p는 기존 방법에 대한 부정적 증거다. 새 후속 선택을 포함하는 이력 조건부 탐색의 상한을 제공하지 않는다. ReplaySSM은 Qwen3.5-4B의 128K PG-19 고정 텍스트에서 NVFP4 읽기와 FP32 재귀를 분리해 KL을 .136에서 .0038로 낮췄다. StateTier는 실행 중 반올림의 누적을 설명하고 StateCake는 GDN 분기 저장량을 5.8배 줄였다. 어느 결과도 144.83/150 MB의 16K MATH 자유 생성에서 동일 탐색 비용으로 이력 보존의 정확도 이득을 결정하지 않는다."
  open: "현재 배분과 동일한 관측 정보를 사용하는 두 공동 탐색 가운데 자기 경로의 이전 코덱 전환 이력을 추가로 사용하는 방법이 동일한 구축 비용과 실제 메모리 상한에서 최강의 공통 후속 선택 및 기존 전체 일정보다 3%p 이상 개선하는가."
  reason: "수정안에는 'Diff: none'이라고 명시돼 있다. 이전 공통 FP32 복원 문제는 'Each path generates its own tokens'와 전체 문항 비교로 해결된 상태다. present earlier, first raised now — 'It conditions the compiled choice on the preceding codec transition, recorded during decoding'와 'Use measured fork coverage to bound the possible end-to-end gain'은 서로 다른 적용 범위를 전제한다. 제 지난 PARK는 동일 토큰 경로 밖에서 두 정책의 행동이 같다는 조건을 잘못 가정했다. 실제 전환 이력이 절반씩 나타나고 두 후속 행동의 정확도가 각각 72/60과 60/72이며 다른 공통 방법이 66% 이하라면 이력별 선택은 72%, 최선 공통 선택은 66%다. 동일 입력에서 두 경로가 생성한 토큰열의 완전 일치율은 0이어도 이 6%p 이득이 가능하다. 따라서 현재 200문항 선별은 유효한 방법을 폐기할 수 있다. 이 문제가 단독 차단 사유다. 일치 경로 선별은 생성이 바뀐 사례를 제외하지만 편향 방향은 확정할 수 없다. 1200문항, 불일치율 .15, 8개 단측 비교의 약 2.8%p 오차와 약 5.8%p 필요 관측 이득은 계획값이다. 기존 일정 선택의 실패나 아직 구현되지 않은 탐색이라는 사실은 질문의 가치를 종결하지 않는다."
  contribution: "출력 길이에 따라 KV와 실행 상태를 함께 배분할 때 현재 정밀도만으로 경로를 합쳐도 되는지 결정한다. 승리하면 전환 이력을 보존하는 공동 탐색을 채택하고, 유효한 패배이면 시험한 전환과 예산에서 이력 관리 비용을 생략한다."
  repair: "동일 토큰을 생성한 두 경로의 일치율을 정책 적격성과 전체 개선 상한으로 사용하지 않는다. 실제로 한 요청이 도달한 전환 상태에서 가능한 후속 행동을 같은 접두부와 상태에서 분기해 평가한다. 비판정용 생성에서 실제 전환 도달 빈도와 허용된 후속 행동 집합의 회복 가능 이득을 측정하고, 공통 선택 및 PK 대비 후향적 상한을 계산한다. 현재 관측 정보와 구축 비용을 일치시킨 이력 사용·미사용 탐색을 모두 유지한다. FP32 복귀와 KV 강등의 실제 피크를 포함하고 전체 신규 문항에서 기존 최강 방법과 비교한다. 이력별 배분의 가치는 기본 판정에 유지하며 동일 토큰 이식은 원인 확인용으로 한정한다."
  accept_if: ""
  design: "decision: 공동 KV·실행 상태 탐색에서 이전 압축 전환 이력을 보존할지 결정한다. rival: 동일한 현재 배분 정보와 합법적 후속 행동, 동일 구축 비용을 쓰면서 이전 전환 이력을 사용하지 않는 최선의 탐색 및 최강 기존 전체 일정. estimand: 각 상한에서 고정된 이력 사용 정책의 전체 신규 MATH 문제별 정확도와 각 경쟁 정책의 정확도 차이. contrast: Qwen3.5-4B W4, 144.83/150 MB, 출력 16384토큰, finalize87에서 실제 단일 경로의 전환 도달과 후속 행동별 회복 가능성을 먼저 평가한다. 이력 사용 탐색, 이력 미사용 탐색, 최선의 전체 일정 탐색, PK, LS, 적격 SPK·정적 방법·PM-KVQ·GGA+PW를 동일 메모리와 구축 비용 조건에서 비교한다. 상한별 신규 1200문항을 목표로 모든 적격 경쟁 방법 대비 동시 95% 하한 +3%p를 판정하고 전환 비용과 실제 분산을 확인한다."
```

```searches
searches:
- {query: "ReplaySSM NVIDIA recurrent quantization Qwen3.5 state replay accuracy 128k", where: "arXiv / NVIDIA Technical Blog, 2026-12-14", hits: ["arXiv:2610.13778 ReplaySSM: Cache SSM Inputs, Not State"], open: "재귀 정밀도와 읽기 정밀도 분리의 효과는 확인됐으나 동일 메모리의 전환 이력별 후속 배분 정책이 주는 정확도 이득은 미검증이다."}
refs:
- {id: "arXiv:2610.13778", title: "ReplaySSM: Cache SSM Inputs, Not State", url: "https://arxiv.org/html/2610.13778v1", checked: "2026-12-14"}
- {id: "NVIDIA:ReplaySSM", title: "ReplaySSM: Rethinking State Storage for Faster Hybrid-Model Decoding", url: "https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/", checked: "2026-12-14"}
papers:
- {id: "arXiv:2610.13778", title: "ReplaySSM: Cache SSM Inputs, Not State", date: "2026-10", result: "§7.4에서 Qwen3.5-4B의 128K 토큰 NVFP4 상태 읽기에 FP32 재귀를 적용해 KL을 0.136에서 0.0038로 약 36배 낮췄다.", assumption: "재귀에 사용하는 체크포인트와 읽기에 사용하는 저정밀도 복사본을 별도로 관리할 수 있다.", endpoint: "PG-19 고정 텍스트의 FP32 대비 KL 및 여러 모델의 과제별 정확도.", open: "여러 메모리 상한에서 이전 압축 이력에 따라 KV와 실행 상태의 다음 배분을 선택할 실익.", contradicts: ""}
```