# K2 재게이트 (revise_2, design route): 질문은 moderate로 유지하지만, 시험 설계 결함 세 가지 때문에 REJECT

이번 candidate.md는 revise_1과 같은 K2이고 새로 고친 곳이 없습니다. 그래서 새로 검색할 요소도 없습니다. 문헌 판단은 앞서 인용한 기록(searches 1054, 1064–1068, 949)과 앞 턴의 웹 검색을 그대로 씁니다.

revise_1에서 저는 PASS를 냈습니다. 그 뒤 Codex의 round-1 재게이트 반론을 검토했고, 그중 두 가지는 판정을 바꾸는 시험 결함이라고 인정합니다. 제가 confirm에서 Codex의 accept_if에 DISAGREE했던 이유는 그 교정문이 주 대비 자체를 바꾸기 때문이었습니다. 반론이 틀렸다는 뜻이 아니었습니다. 이번 판정은 이 반론들을 반영해 PASS에서 REJECT로 바꿉니다.

## objections.md의 반론별 답

| 반론 | 상태 | 근거와 뒤집히는 결정 |
|---|---|---|
| 내 round-1 사유: 상태 혼입, 곡선 중간점 부재, KILL 과잉 | 해소 | 해소한 조항: "all main arms use fp32 state", "b∈{16,4,3,2}", "scope is eviction by SnapKV-D or R-KV scorers…" |
| Codex round-1: 상태 통일, 보정된 혼합 방식, GateSight 제외 근거, 바이트 회계, 군집 대응 | 해소 | GateSight 제외 근거(코드 없음, 정밀도 축 없음, KILL 범위 밖)는 충분합니다. |
| Codex re-gate (a): 주 대비가 보존량 대 정밀도의 방향을 판정하지 못함 | **present earlier, first raised now** (제가 revise_1에서 표현 문제로만 넘긴 것) | 원문 조항: root_question "does retaining fewer decoded tokens at higher precision beat PK … reversing the dense-model BreadthKV ordering". Codex 반례(PK 73.6, b2 78, b3 74, b4 70, b16 59)에서는 보정된 b2가 WIN합니다. 그런데 곡선 전체는 다수 보존이 우세하다고 말합니다. 이때 "dense 순서가 역전되었다"고 주장하면 그 주장이 뒤집힙니다. 반면 배포 레시피를 고르는 결정(보정된 evict+quantize 대 PK)은 이 반례에서도 옳습니다. 따라서 고칠 대상은 WIN이 허가하는 주장의 범위입니다. 대비는 그대로 둡니다. |
| Codex re-gate (b): 보정으로 고른 팔만 KILL에 들어감 | **present earlier, first raised now** (Codex가 '이 수정이 만듦'으로 표시) | 원문 조항: "only the arm picked by calibration enters WIN" + "KILL: upper bound < +3 for the primary arm". 보정된 b2와 R-KV가 지고 1시드 곡선의 b4가 PK보다 분명히 높아도 KILL이 발동합니다. 그러면 "D1 KV 축은 정밀도"라는 결정이 잘못 내려집니다. |
| Codex re-gate (c): PK 행만으로 대응 반폭을 계산해 모집단을 ≥8K로 바꿈 | **present earlier, first raised now** (제가 confirm에서 인정함) | 원문 조항: "From the E-0111 PK per-unit rows compute the paired half-width … If the half-width exceeds 3.0, restrict the primary contrast to items with A0 ≥8K". 새 팔과의 공분산이 없으면 이 계산은 불가능합니다. 이 계산에 기대어 모집단을 바꾸면, 전체 1086문항에 대한 배포 결정이 부분집합의 결과로 대체됩니다. Inconclusive일 때 "extra seeds on the ≥8K slice only … then the same rule"도 같은 결함입니다. |
| 비용 (Codex 22.5 GPU-h 투영) | 차단 아님 | 64 GPU-h 상한 안입니다. |
| K1의 반론들 (Codex·Claude) | 무관 | K1은 revise_1에서 K2로 병합되었고, 이식 시험은 철회되었습니다. |

나머지가 모두 고쳐져도 남아 차단할 단일 반론은 (b)입니다. KILL이 평가된 곡선 팔의 증거를 무시한 채 퇴출을 폐기할 수 있으면, D1의 KV 축 결정이 반대로 내려질 수 있습니다.

## 질문의 가치와 design route 적용

- **class**: moderate를 유지합니다.
  - 공개된 상충 결과(BreadthKV의 dense 결과 대 GateSight의 하이브리드 결과)를 같은 하이브리드, 같은 바이트에서 가릅니다.
  - 그 결과가 D1의 KV 레시피를 바꿉니다.
  - 기록이나 문헌 중 이 질문을 이미 정했거나 풀 수 없다고 보인 것은 없습니다.
- **design route**: 남은 반론 세 가지는 모두 시험에 관한 것입니다(주장 범위, 선택 규칙, 정밀도 추정과 모집단). 그래서 design route를 적용해 `design`을 채웁니다.
- **accept_if**: 같은 팔, 문항, 종점, 예산을 유지하면서 세 반론을 모두 해소하는 교정이 가능합니다. 팔·문항·실행을 하나도 추가하지 않으므로 그 교정문을 `accept_if`에 그대로 적습니다. 이 교정은 confirm에서 Codex 교정문에 반대했던 지점을 피합니다. 보정된 SnapKV-D − PK를 유일한 주 대비로 유지하고, 곡선은 확인 대비로 올리지 않습니다.

```gate
gate:
- {id: "K2", verdict: REJECT, class: moderate, pattern: "", parent: "", missing: "", searched: "2026-12-13 재사용: searches.jsonl 1054, 1064–1068, 949; 앞 턴 웹 'hybrid linear attention model KV cache eviction versus quantization equal memory long reasoning Qwen3.5 2026'; Codex round-1 re-gate의 'SnapKV-D Qwen3.5 calibrated…', 'GateSight … github', 'Random Attention / SealKV release'(2026-12-13) 인용. 수정분 없음 → 새 검색 없음", nearest: "arXiv:2610.05685 BreadthKV §3 Eq.(1), §5.1: dense 3모델에서 보정된 퇴출+양자화가 순수 퇴출보다 17/18 조건에서 우위; arXiv:2610.14754v2: Qwen3.8 하이브리드에서 보존 비율만 보고하며 정밀도 축 없음; 내부 E-0111 closed kill (PK = fp32 상태 + progressive KV), O-new-1~3, E-0100", shown: "dense에서는 보정된 수량×정밀도 혼합이 순수 퇴출보다 우위. 하이브리드에서 상태를 고정하고 동일 바이트로 수량과 정밀도를 비교한 결과는 없음", open: "Qwen3.5-4B W4, 144.83 MB, fp32 상태, 16K MATH, 1086문항에서 보정된 SnapKV-D − PK ≥ +3점인가(배포 레시피); b∈{16,4,3,2} 곡선의 방향(보존량 대 정밀도)", reason: "판정을 정하는 반론 세 가지, 모두 시험에 관한 것. (a) present earlier, first raised now: root_question의 'reversing the dense-model BreadthKV ordering'. 보정된 b2만 이기고 곡선이 다수 보존 우세(b16 < b4 < b3 < b2)인 경우에도 WIN이 나와 역전 주장이 잘못 허가됨. 레시피 선택 자체는 옳음. (b) present earlier, first raised now: 'only the arm picked by calibration enters WIN' + 'KILL: upper bound < +3 for the primary arm'. 1시드 곡선의 b4가 PK를 분명히 넘어도 퇴출이 폐기되어 D1 축 결정이 뒤집힘. (c) present earlier, first raised now: 'From the E-0111 PK per-unit rows compute the paired half-width … restrict … to items with A0 ≥8K'. 새 팔과의 공분산 없이는 계산 불가이고, 그 결과로 배포 모집단이 바뀜(Inconclusive의 '≥8K slice only … then the same rule'도 같음). 나머지가 다 고쳐져도 남는 단일 차단 반론은 (b)", contribution: "하이브리드 Qwen3.5-4B에서 상태를 fp32로 고정하고 동일 시퀀스당 바이트를 쓸 때, 보정된 evict+quantize(BreadthKV 레시피)가 전 토큰을 보존하는 progressive 저비트 KV(PK)를 16K 장추론에서 이기는지 판정해 D1의 KV 레시피를 정하고, 보존량별 곡선으로 보존량 대 정밀도의 방향을 보고한다", repair: "WIN이 허가하는 주장을 배포 레시피 우열로 한정하고 방향 주장은 곡선 판독에 둘 것; KILL에서 평가된 곡선 팔의 증거를 배제하지 말 것; PK 단독 행에 의한 반폭 계산과 ≥8K 모집단 전환을 제거할 것", accept_if: "주 대비, 팔, 시드, 문항(E-0111 1086 pm), 예산(144.83 MB, fp32 상태), 16,384토큰 상한, 보정 규칙은 그대로 둔다. (1) 주 모집단은 1086문항 전체로 고정한다. Stage 0의 'PK 행으로 대응 반폭 계산 후 ≥8K 제한' 조항을 삭제하고, 대응 반폭은 Stage 1 주 팔 1시드와 PK의 문항별 대응차로 보고만 한다. Inconclusive 시 ≥8K 추가 시드 결과는 보조 보고이며 전체 판정을 대체하지 않는다. 구간이 +3을 가로지르면 미결로 기록한다. (2) WIN(보정된 SnapKV-D − PK ≥ +3, 문항 군집 대응 95% 하한 > 0, 길이 구간 손실 ≤ 3, 독립 바이트 감사 통과)은 'BreadthKV식 보정 evict+quantize 레시피가 이 예산에서 PK보다 낫다'만 선언한다. '더 적은 토큰을 더 높은 정밀도로'라는 방향이나 'dense 순서 역전'은 1시드 곡선 b∈{16,4,3,2}의 PK 대비 대응 추정치로만 보고하며 확인적 주장이 아니다. (3) KILL은 주 팔(그리고 실행했다면 R-KV 팔)의 상한 < +3이고, 동시에 평가된 어느 곡선 팔도 PK 대비 1시드 대응 95% 하한 > 0이 아닐 때만 선언한다. 어느 곡선 팔이 그 조건을 넘으면 해당 작동점은 미결로 기록하고 퇴출을 폐기하지 않는다. (4) 바이트 감사는 g128 코덱 스케일, 프롬프트, bf16 잔여 창, 퇴출 버퍼, 점수 작업 공간을 포함해 각 팔의 실제 보존 토큰 수를 확정하며, 어느 팔이든 PK의 계상 피크를 넘으면 그 팔의 결과는 무효다. KILL 범위는 SnapKV-D·R-KV 점수기, 평가한 비트 폭, fp32 상태, 144.83 MB, 16K 상한으로 한정하고 상태 신호 점수기(GateSight), 다른 예산·상태 코덱, 순환 상태 대체에 관한 인과 주장은 제외한다.", design: "decision: 메모리 한도가 있는 하이브리드(Qwen3.5-4B W4, fp32 상태, 144.83 MB/시퀀스)의 16K 장출력에서 생성 KV 바이트를 보정된 evict+quantize(BreadthKV 레시피)에 쓸지, 전 토큰 progressive 저비트 KV(PK)에 쓸지 — D1의 KV 레시피; rival: BreadthKV(2610.05685)의 dense 결과가 하이브리드로 옮겨짐(다수 보존 우세, 퇴출은 cap 증가) 대 GateSight/R-KV의 '퇴출 거의 무손실'; estimand: 1086 E-0111 pm 문항 × 3시드, 문항 군집 대응 정확도 차 [보정된 SnapKV-D] − PK, cap률 차와 A0 길이 구간별 분해 포함; 보조로 1시드 곡선 b∈{16,4,3,2}와 R-KV 점수기 팔의 PK 대비 대응 차; contrast: 모든 팔 fp32 상태, 동일 계상 피크 144.83 MB(코덱 스케일·프롬프트·bf16 창·퇴출 버퍼·점수 작업 공간 포함 독립 감사), 마스킹 fake-quant 하네스(D-088), PK는 기존 E-0111 행 재사용"}
```

```searches
searches: []
refs: []
papers: []
```
