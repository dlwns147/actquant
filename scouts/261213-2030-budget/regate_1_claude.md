# 재게이트 결과 (revise_1): K1은 K2에 병합, K2는 통과

- **K1:** 원래의 이식 시험은 철회되었습니다. 대신 들어온 새 질문은 수정된 K2와 결정적 대비가 같으므로 MERGE합니다.
- **K2:** 제가 앞서 제기한 반대 사유와 Codex 게이트의 반대 사유가 모두 해소되었습니다. 남은 지적은 판정을 바꾸지 않아 PASS로 판정합니다.

새 웹 검색은 하지 않았습니다. 수정판이 새로 들인 요소는 BreadthKV의 SnapKV-D 점수기, Random Attention, SealKV입니다. 이 중 이미 BreadthKV 본문(map 315)이나 frontier에 있는 것은 그것으로 확인했습니다. 나머지 두 가지는 판정을 가르지 않아 별도 확인이 필요 없었습니다.
- **Random Attention:** 이번 대비에 기여하는 바가 KILL 범위를 넓히는 것뿐입니다.
- **SealKV:** 후보 스스로 Qwen3.5-4B에는 적격이 아니라고 밝혔고, 그 판단 근거는 공개 README의 지원 조건(vLLM 0.16.0, 헤드 차원 128 대 모델의 256)입니다.

하이브리드에서 동일 바이트로 퇴출과 양자화를 비교한 결과는 오늘 이미 조회했습니다. 근거는 2026-12-13 기록(searches 1064–1068)과 앞 턴의 웹 검색입니다.

## K1 (수정판)

**제 이전 사유:** "WIN이면 … 동일 바이트 서빙 대결이고, LOSS여도 … 같은 대결을 직접 돌려야 함."
- 수정판은 이 사유를 그대로 받아들였습니다. "중간값 이식의 양성·음성 어느 쪽도 실제 퇴출 방식과 PK의 비교를 대신할 수 없다"는 판단 아래 이식 시험을 주 판정에서 제외했습니다.
- 따라서 이 사유는 해소되었습니다.

**Codex의 사유 (부분 정보로 상대 로짓만 움직여도 +10%p가 나오는 반례):**
- 수정판은 전체 자유 출력에서의 정확 일치율로 지표를 고치는 방안을 적었지만, 그 시험을 실행하지는 않습니다.
- 이 사유는 이제 판정에 무관합니다. 후보가 밝힌 부활 조건("직접 비교에서 퇴출 방식이 이기고 … 보존할 페이지가 달라지는 후속 정책이 생길 때")은 결과에 따라 행동이 실제로 갈리는 조건이므로 그대로 유지합니다.

**새 질문 ("FP32 상태 유지 시 R-KV 퇴출 대 PK"):**
- 대비가 수정된 K2와 같습니다. 상태는 fp32, 예산은 144.83 MB, 생성 KV 퇴출과 PK 비교, 16K 상한 MATH입니다.
- K2에 더하는 것은 세 가지이고, 어느 것도 새 대비가 아닙니다.
  - Random Attention, SealKV, PM-KVQ 대조군
  - +5%p 동시 하한 기준
  - 새 640쌍 문항
- 문제로 새로 생긴 것은 두 가지입니다 (`created by this revision`).
  1. "모든 적격 대조군 대비 동시 95% 하한 > +5%p"와 "구간 전체가 ±5%p 안이면 동률"이라는 조건은 640쌍에서 판정할 수 없습니다. 후보 자신의 계산으로 단일 대비의 반폭이 약 3.5%p입니다. 동시 대비에서는 더 넓어지므로, 참 효과가 약 9%p 미만이면 어느 판정도 나오지 않습니다.
  2. "적격 대조군"이 포트 작업이 끝나야 정해집니다. 따라서 착수 전에 판정 규칙을 고정할 수 없습니다.
- 이 두 문제는 K2에 병합하면 함께 사라집니다. 그래서 MERGE로 판정합니다.

## K2 (수정판)

**제 이전 사유와 그것을 해소한 조항:**

| 이전 사유 | 해소한 조항 | 판정 |
|---|---|---|
| "R-KV 팔은 GGA+PW 상태, PK는 fp32 상태" | "all main arms use fp32 state" (rival iii) | 해소 |
| "BreadthKV식 중간점이 없어 곡선을 판정 못 함" | "b∈{16,4,3,2}" 곡선 + 60문항 보정 b (BreadthKV §method 재현) | 해소 |
| "KILL이 잘못된 폐기를 낳음" | "scope is eviction by SnapKV-D or R-KV scorers with calibrated bits, fp32 state, 144.83 MB, 16K cap. It does not cover state-signal scorers…" | 해소 |
| 창·버퍼를 바이트에 포함 | "deducts the bf16 window, the 128-step eviction buffer, the score workspace and the prompt … independent script recomputes peak bytes" | 해소 |

**Codex의 사유:**
- **상태 코덱 통일:** 해소되었습니다.
- **보정된 혼합 보존 방식:** 보정된 b 팔이 들어와 해소되었습니다.
- **GateSight 제외 근거:**
  - 공개 코드가 없습니다.
  - 공개 행은 Qwen3.8-27B/125B에서 보존 비율로만 측정되어 정밀도 축이 없습니다.
  - KILL 범위에서 상태 신호 점수기를 명시적으로 제외했습니다.
  - 이 세 가지면 충분합니다.
- **문항 단위 대응 추론:** 문항별 군집 대응 추론이 들어왔고, 반폭은 Stage 0에서 실측합니다.
- **R-KV 블록 반환 비용:** D-088의 fake-quant 마스킹 하네스에서 코덱 공식으로 바이트를 계산하므로 이번 판정과 무관합니다. 실측 피크는 WIN 이후에 잽니다.

**정밀도:**
- E-0111의 문항별 행은 패킷에 없어 제가 직접 계산할 수 없었습니다.
- 다만 1086문항, 불일치 25%, 문항 내 상관이 최악(1)이라고 가정하면 SE는 √(0.25/1086) ≈ 1.52, 반폭은 약 3.0%p입니다. 이것이 Codex 추정 범위(1.7–3.0)의 위쪽 끝입니다.
- WIN 조건(Δ≥+3이면서 하한>0)과 KILL 조건(상한<+3)은 이 범위에서 모두 도달 가능합니다.
- Stage 0의 규칙("반폭이 3.0을 넘으면 착수 전에 ≥8K 문항으로 제한")은 실행 전에 고정된 사전 규칙입니다. 값이 어떻든 실험을 돌린다는 행동은 같으므로 PARK 사유가 아닙니다.

**처음 제기하는 지적 (`present earlier, first raised now`, 판정에는 영향 없음):**
1. **PK의 상한 도달 중 일부는 메모리 한계에서 잘린 실행일 수 있습니다.**
   - 원 후보는 "eviction wins only because it lets generation run past L(M)"라고 적었습니다. 94.5 MB를 16K로 나누면 토큰당 5.9 KB로, KV2의 6.3 KB보다 작습니다.
   - 그러면 b=2 팔은 메커니즘 M1이 맞든 M2가 맞든 PK를 이길 수 있습니다.
   - 수정판은 이 경우를 이미 다룹니다. "A mild-eviction arm … beating PK while b=16 loses would select the 'evict only the overflow' recipe"라고 적어, 이 결과를 다른 방법을 채택하는 결과로 구분해 두었습니다.
   - 따라서 M1과 M2의 구분은 주 대비가 아니라 곡선의 기울기(b=16 대 b=2)로만 읽어야 합니다.
   - 이 점 때문에 root_question의 표현 "reversing the dense-model BreadthKV ordering"과 contribution의 "loses → BreadthKV transfers"는 부정확합니다. 보정된 BreadthKV식 팔이 PK를 이기는 것은 BreadthKV 방법 자체가 이긴 것이고, 순서의 역전은 곡선이 판정합니다.
   - 이것은 표현의 문제일 뿐 판정은 같습니다.
2. **WIN의 "ships"는 MATH만으로 채택을 결정합니다.**
   - D-066/CHARTER 3b는 "MATH alone not enough"라고 정하고 있으므로 채택 문구에 ZebraLogic을 넣어야 합니다.
   - 이는 이 질문의 판정 이후 단계에 대한 조건이므로 차단 사유가 아닙니다.

나머지 지적이 모두 고쳐진 뒤에도 차단할 단일 지적은 없습니다. class는 moderate로 유지합니다. 이유는 두 가지입니다.
- 공개된 상충 결과(BreadthKV의 dense 결과 대 GateSight의 하이브리드 결과)를 하이브리드에서 동일 바이트로 가르는 질문입니다.
- 그 결과가 D1의 KV 축 선택을 바꿉니다.

```gate
gate:
- {id: "K1", verdict: MERGE, class: moderate, pattern: "split", parent: "K2 (revise_1): estimand = paired MATH acc [SnapKV-D/R-KV eviction, calibrated b, fp32 state] − PK at 144.83 MB, 16K cap, 1086 E-0111 pm items × 3 seeds; status: PASS in this re-gate", missing: "", searched: "2026-12-13 재사용: searches.jsonl 1054, 1064–1068; 앞 턴 웹 'hybrid linear attention model KV cache eviction versus quantization equal memory long reasoning Qwen3.5 2026'; SealKV 지원 조건은 후보가 인용한 README(헤드 차원 128, vLLM 0.16.0)", nearest: "K2 수정판(같은 대비); arXiv:2610.05685 BreadthKV §method; 내부 E-0111 closed kill (PK = fp32 상태 + progressive KV)", shown: "K2 수정판이 같은 상태(fp32), 예산, 문항, 대조군 PK에서 R-KV 퇴출을 이미 대비함(R-KV 점수기 팔 포함). 이식 시험은 작성자가 철회함", open: "K2에 없는 것: Random Attention 점수기 팔(KILL 범위 확장일 뿐), SealKV(Qwen3.5-4B 헤드 차원 256으로 부적격)", reason: "새 질문은 K2 수정판과 결정적 대비가 같음. 추가 요소는 새 대비가 아님. 이 수정이 만든 결함: 640쌍 단일 대비 반폭 약 3.5%p에서 '동시 95% 하한 > +5%p'와 '구간 전체 ±5%p 동률'은 참 효과 약 9%p 미만이면 판정 불가이고, '적격 대조군'이 포트 완료 후에야 정해져 판정 규칙을 미리 고정할 수 없음. K2에 병합하면 둘 다 사라짐", contribution: "K2와 동일", repair: "", accept_if: ""}
- {id: "K2", verdict: PASS, class: moderate, pattern: "", parent: "", missing: "", searched: "2026-12-13 재사용: searches.jsonl 1054, 1064–1068, 949; 앞 턴 웹 검색(ThinKV, ARKV, HqeKV, 2512.12008: 하이브리드 동일 바이트 비교 없음); arXiv abs 2610.14754v2. 수정판이 새로 들인 SnapKV-D 점수기와 BreadthKV 레시피는 map 315 및 후보가 인용한 §method로 확인", nearest: "arXiv:2610.05685 BreadthKV: dense 17/18에서 보정된 퇴출+양자화가 순수 퇴출을 이김; arXiv:2610.14754v2 GateSight: Qwen3.8 하이브리드에서 정밀도 축 없이 보존 비율로만 측정; 내부 E-0111 closed kill (PK = fp32+progressive KV), O-new-1~3, E-0100", shown: "dense에서는 보정된 수량×정밀도 혼합이 순수 퇴출보다 우위. 하이브리드에서 상태를 고정하고 동일 바이트로 수량과 정밀도를 비교한 결과는 없음", open: "Qwen3.5-4B W4, 144.83 MB, fp32 상태, 16K MATH에서 보정된 SnapKV-D(+R-KV) − PK ≥ +3점인가; 곡선 b∈{16,4,3,2}의 기울기로 M1과 M2를 가름", reason: "이전 사유 세 가지(상태 혼입, 곡선 중간점 부재, 과도한 KILL)와 Codex 사유(같은 상태, 보정된 혼합 방식, GateSight 제외 근거, 바이트 회계, 군집 대응 추론)가 모두 해소됨. WIN과 KILL 모두 반폭 1.7–3.0 투영에서 도달 가능함. 처음 제기하는 두 지적(L(M) 절단으로 b=2 팔이 메커니즘과 무관하게 이길 수 있음; 'reversing BreadthKV ordering'이라는 표현)은 수정판의 'evict only the overflow' 조항과 곡선 판독으로 이미 처리되어 판정을 바꾸지 않음. 채택 문구에는 D-066에 따라 ZebraLogic을 넣어야 함(판정 이후 단계)", contribution: "하이브리드 Qwen3.5-4B에서 상태를 fp32로 고정하고 동일 시퀀스당 바이트를 쓸 때, 생성 KV를 퇴출하고 남은 KV의 비트를 올리는 방식이 전 토큰을 보존하는 progressive 저비트 KV를 16K 장추론에서 이기는지 판정하고, 보존 수준별 곡선으로 하이브리드의 순환 층이 퇴출 비용을 낮추는지(M2) dense 설명(M1)이 그대로 성립하는지를 가린다", repair: "", accept_if: ""}
```

```searches
searches: []
refs: []
papers: []
```
