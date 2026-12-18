제 선택은 **STC-1의 step 11을 수정하고 `(22,16)`의 `(4,0)` 배치를 유지한 채 PARK**하는 것이다. 이후 G-81의 KV 비용 모델을 설계하고, 게이트를 통과한 후보에 다음 첫 검증을 배정한다. `stc1_review_2.md`의 “use G^wb_T = 0 and G^wb_i = A_{i+1}ᵀ(F_{i+1} + G^wb_{i+1})”가 타당성 수정의 근거다. 저장 시점의 주입에 같은 시점의 readout을 잘못 청구하면 비용 차이의 부호와 DP 선택이 뒤집힐 수 있다. 수정 비용은 수식과 read/write 순서 검토, 재검토 1회다. PARK를 해제할 증거는 여전히 없다.

**순위는 1 → 2 → 3이다.** 1은 세 번째 설계 라운드지만 step 11의 타당성 수정으로 한정하면 Portfolio 예외에 해당한다. 2는 전체 screened A의 4-bit 경로에서 `(4,0)`의 유지 근거를 직접 확인한다. 최대 1.5 GPU-h로 가치 있는 관측을 얻지만, 성장만으로 STC-1을 재개할 수는 없다. `R_t`와 함께 정렬 및 readout 오차를 보고, 같은 입력의 `C+`가 4-bit A와 더 저렴한 P를 이겨야 한다. 3은 더 많은 head와 폭을 측정하고 새 비용을 검증해야 한다. DP가 다른 배치를 고른다는 사실만으로는 G-80의 성공 기준인 동등 실측 메모리에서의 품질 개선을 충족하지 못한다.

**3의 넓은 발상은 이미 출판됐다.** PACE는 잔차를 `e_h/(1−a_h^{2dP})`로 보정해 민감도를 매기고, STEPQuant는 유한 지평의 수명 가중치를 왜곡에 곱한다. LeapQuant는 erase 항과 반복 주입을 포함한 오차 재귀를 제시한다. LoReS는 전파 연산자가 고정되고 반올림이 조건부 비편향일 때 교차항이 기댓값에서 사라지는 조건을 준다. 이 가정 아래에서 수명 가중이나 오차 누적 자체를 다시 입증할 필요는 없다. 패킷에서 확인되는 미해결 문제는 **실측한 scale–state 피드백과 상관된 write 오차가 GGA Eq. 8의 배치 순위를 언제 개선하는가**다. 동적 scale을 기준 trajectory의 scale로 바꿔 폭주를 줄인 기존 결과는 강한 경쟁 설명이다. GDN-0.8B에서 얻은 그 결과로 Qwen3.5-4B의 16,384-write screened A 경로까지 판정할 수는 없다. 반대로 4-bit 경로 하나가 안정적이어도 다른 head에서 성장 효과가 3 bit 이하로 한정된다고 결론낼 수는 없다. [frontier.md](frontier.md)

2와 3은 같은 STC-1 객체의 두 설계 후속 작업 뒤에 제안된 재량적 시작이다. 패킷은 E-0149 p1을 제안된 probe로 제시하며, 예외를 적용할 등록된 결정적 단계나 사용자 요청은 확인되지 않는다. G-62에 따라 상태 비용과 배치는 개별 head를 유지해야 한다. G-57의 2-bit **기준 경로** 금지는 허용된 기준에서 2-bit 폭의 오차를 관측하는 것과 구별된다. 3을 독립적인 수학 모델의 가정 검증에서 D1의 단일 축 배치 그리드로 확대하면 D-141에도 위배된다. G-81의 순서상 KV는 상태 라인의 수정과 PARK 뒤에 온다. KV에는 `ksm1`의 `known` 판정이 있지만, 패킷에 검증된 matched KV-score 첫 시험은 없다. 세 옵션 중 어느 것도 그 공백을 다루지 않는다.

`grounding.md`, 최근 여섯 첫 시험의 원장, E-0148/E-0149 원자료, GGA 원문과 배포 커널은 확인할 수 없었다. 따라서 네 번째 시작 조건, probe의 등록 여부와 비용 추정, 실제 read/write 순서, 문헌상의 정확한 선행 여부는 독립적으로 검증하지 못했다.

```decision_review
own: {choice: "Step 11 타당성 수정 후 STC-1 PARK 및 (22,16)의 (4,0) 유지. 다음 재량 시작은 게이트를 통과한 KV 비용 모델의 첫 시험에 배정", why: "GGA Eq. 8 기준 비용 차이의 부호를 수식 수정과 재검토 1회로 바로잡는다. 현재 상태 배치를 바꿀 증거는 없으며 G-81의 다음 목표는 KV다."}
ranking: [1, 2, 3]
reasons: {1: "상태 frontier 1의 Eq. 8 비교 타당성을 복구한다. 세 번째 설계 라운드이므로 확인된 오류 수정과 재검토에 한정하며 GPU 측정 비용은 없다.", 2: "상태 frontier 1의 screened A에서 4-bit 유지 및 PARK 재개 조건을 최대 1.5 GPU-h로 좁힌다. 같은 객체의 추가 시작이며 C+ 대 A·P의 우위는 확인하지 못한다.", 3: "상태 frontier의 반복 오차·scale 피드백 공백을 겨냥하지만 전 head·폭 계측과 독립 검증 비용이 미산정이다. 같은 객체를 확장하며 PACE·STEPQuant의 수명 가중을 재질문한다. G-80을 바꾸려면 동등 실측 메모리에서 새 비용 모델의 우위를 보여야 한다."}
violations: [{option: 2, rule: "Portfolio", line: "After two follow-ups on one object (design turns at the gate count too), the next discretionary start goes to another topic"}, {option: 3, rule: "Portfolio", line: "After two follow-ups on one object (design turns at the gate count too), the next discretionary start goes to another topic"}]
missing: ["CHARTER §1.1 G-81, RESEARCH.md, frontier.md KV 1–4행. 상태 라인을 PARK한 뒤 고정 W4 hybrid에서 장기 decode 중 K/V 오차가 답 선택에 미치는 영향을 모델링한다. 동일 codec과 실측 메모리에서 DEFECT식 key 가중 및 강한 progressive 기준을 넘어설 검증 가능한 예측이 나온 경우 첫 시험에 배정한다."]
```