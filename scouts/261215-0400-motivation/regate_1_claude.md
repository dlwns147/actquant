## K2 재게이트: REJECT 유지, 가치 등급은 incremental → moderate

후보 본문은 바뀌지 않았고, 두 게이트의 가치 판단이 갈려서 다시 판정했습니다. 설계 결함 때문에 판정은 REJECT 그대로입니다. 등급은 moderate로 올렸으므로 아래 첫 테스트로 넘어갑니다.

### 1. 가치 판단이 갈린 부분
- **상대 게이트의 판단 (strong).** 이길 경우 결정은 "하이브리드 KV 배분기는 현재 질의 외에 예정된 순환 상태 쓰기 정밀도를 이용해 보호할 키를 골라야 한다"입니다. 근거로는 "어느 결과도 예정된 상태 쓰기 정밀도를 이용한 미래 키 강등 선택의 완전 생성 이득을 직접 판정하지 않았다"를 들었습니다.
- **제가 incremental로 본 근거.** E-0117에서 순위 불일치는 잦았지만 teacher-forced regret은 매우 작았습니다.
- **E-0117을 이 후보에 대어 보면 판정 근거가 되지 못합니다.**
  - 종점(endpoint)이 다릅니다. E-0117은 teacher-forced 국소 손실이고, 이 후보는 16,384 cap까지 완전 생성한 답의 정답률입니다.
  - 대조군과 비용도 다릅니다. E-0117은 가능성 검사였고, 코덱 무관 예측기와 맞붙인 적이 없습니다.
  - 국소 regret이 작아도, 오래 생성하는 동안 오차가 누적되어 답이 달라질 수 있습니다(E-0096/E-0100: 실패는 더 길어진 출력과 cap 도달로 나타남). 그래서 E-0117이 이 질문을 이미 결정했다고 보일 수 없습니다.
- **두 결과 모두 결정을 바꿉니다.** 이기면 KV 할당기에 코덱 입력을 추가하고, 지면 상태별 미래 query 예측기 개발이 중단됩니다.
- 따라서 중복임도, 어떤 결정도 바꾸지 못함도 보일 수 없으니 규칙대로 **moderate (value cleared)**입니다.
- 처음 판정 때 "선택기 특징 추가라서 incremental"이라고 한 것은 판정할 결정을 제가 임의로 좁혀 바꾼 것이라 철회합니다.

### 2. 결함별 상태
1. **헤드룸 관문이 퇴출을 낼 수 없음 — still open.**
   - 이전 판정 근거: "A/B는 강등 후 다른 샘플 경로이므로 … best-of-{A,B}는 대략 불일치율/2만큼 부풀려짐."
   - 후보 본문은 그대로입니다("Count the retrospective best of A/B as an optimistic bound … If its upper confidence bound is below 3 points, retire").
   - 상대 게이트의 design도 같은 사후 최대치를 씁니다. 그 설계의 "같은 난수에서 결과도 같다" 조건은 행동이 끝까지 같을 때에만 성립합니다. A와 B는 정의상 갈라지므로 잡음을 없애 주지 못합니다.
2. **첫 강등 상한과 반복 정책의 범위 불일치 — present earlier, first raised now (상대 게이트).**
   - 이미 문제를 드러낸 원래 문구: "At the first binding demotion, run both legal choices … retire this action family."
   - 반례: 첫 선택은 정답을 바꾸지 않고 두 번째 선택만 5%를 바꾸는 경우입니다. 이때 상한 0점으로 행동군을 퇴출하는데 실제 이득은 5점입니다.
   - 뒤집히는 결정: 행동군 퇴출.
3. **코덱이 공개 일정(cap, 위치)에서 계산 가능할 수 있음 — present earlier, first raised now (상대 게이트).**
   - 이미 문제를 드러낸 원래 문구: "The matched ablation pools codecs and uses the same inputs otherwise."
   - 위치를 입력으로 받는 통합 예측기도 같은 구간을 나눠 적합할 수 있습니다. 그러면 "상태 정보"라는 말이 붙어도 실제로는 예측기 용량 차이만 남습니다.
   - 뒤집히는 결정: conditioned policy 채택.
- **나머지가 모두 고쳐져도 막는 단일 결함은 (1)입니다.** 표본 잡음을 기준으로 삼는 null 대조 없이는, 어떤 상한 검사도 "효과 없음"에서 행동군을 퇴출할 수 없습니다.

### 3. 이번 재게이트에서 새로 검색한 것
후보 본문이 바뀌지 않아 새로 검색할 부품이 없습니다. 처음 게이트 때의 검색(2026-12-15)과 map.jsonl 항목(2611.01909, 2510.00636, 2610.07643)을 그대로 재사용했습니다.

```gate
gate:
- {id: "K2", verdict: REJECT, class: moderate, pattern: "cannot-fail", parent: "", missing: "", searched: "2026-12-15 (이번 대화의 첫 게이트) 'hybrid linear attention KV cache quantization conditioned on recurrent state precision future query forecast 2026'; map.jsonl#54 (2510.00636), #83 (2611.01909), #318 (2610.07643) 재사용; 상대 게이트의 2026-12-14/15 검색(kvpress expected_attention_press.py 포함) 인용", nearest: "arXiv:2611.01909 §§4–5 (state 이식이 9B retrieval을 99% 전환, 코덱 크기의 섭동은 미측정); arXiv:2510.00636 §2.2 식 5 + NVIDIA/kvpress expected_attention_press.py (코덱 무관 미래 query 분포, eviction 점수); arXiv:2610.07643 (샘플링 미래 query, 1.46–2.77× 시간); 내부 E-0117 (PARK 가능성 검사: 잦은 순위 불일치, 작은 teacher-forced regret, 완전 생성 종점은 아님)", shown: "state가 query를 만든다; 코덱 무관 미래 query 예측으로 KV 선택이 가능하다; 국소 teacher-forced regret은 작다. 코덱 조건부 강등 선택이 완전 생성 정답률을 바꾸는지는 아무도 판정하지 않음", open: "같은 live query와 위치를 보는 정책에 예정된 state 쓰기 정밀도를 더하면, 같은 비용의 최선 코덱 무관 정책 대비 16K cap 완전 생성 MATH가 ≥3점 오르는가(96 MB)", reason: "가치 갈림 해소: incremental의 근거였던 E-0117은 teacher-forced 국소 regret으로 종점·대조군이 달라 이 질문을 결정하지 못하고, 두 결과 모두 KV 할당기 설계를 바꾸므로 moderate. 판정을 가르는 설계 결함: (1, still open) 사후 best-of-{A,B} 상한에 표본 잡음 null이 없음. A와 B는 강등 후 토큰이 갈라져 사실상 독립 표본이므로 효과 0에서도 약 불일치율/2(E-0121 환산 0.17 → 약 +8.5점)만큼 부풀고, 'UCB <3이면 퇴출'이 발동할 수 없음(cannot-fail). (2, first raised now) 첫 강등 상한이 반복 정책을 묶지 못함(상대 게이트의 0점 상한 vs 5점 이득 반례). (3, first raised now) 일정이 cap·위치의 결정적 함수이면 같은 분할로 적합한 코덱 무관 정책이 동률일 수 있으나 대조에 없음. 단일 차단 결함은 (1)", contribution: "이기면: 하이브리드 KV 할당기는 live query 외에 예정된 recurrent-state 쓰기 정밀도를 써서 보호할 key 그룹을 골라야 한다(Qwen3.5-4B, 96 MB, 완전 생성 MATH ≥3점). 지면: 검증한 강등 범위에서는 코덱별 미래 query 예측기 개발을 중단하고 같은 비용의 query 기반 정책을 유지", repair: "(1) 헤드룸을 null과 대조: 문항별 H = max(A,B) − max(A,A′), A′는 같은 선택 A에서 강등 시점부터 sampling seed만 바꾼 sham. H의 UCB로 퇴출 판단. (2) 결론의 범위를 상한의 선택 집합과 일치시킴: 첫 강등만 자유롭게 하고 이후 강등은 공통 규칙으로 고정해 결론도 첫 강등으로 한정하거나, 반복 정책 전체에 유효한 상한을 씀. (3) 일정에서 코덱을 계산해 같은 분할로 적합하는 코덱 무관 예측기를 대조 팔로 추가하고, 같은 cap·위치·query에서 서로 다른 합법적 state 쓰기가 가능한지 먼저 확인", accept_if: "", design: "decision: 하이브리드 KV 할당기가 예정된 state 쓰기 정밀도를 KV 강등 선택에 써야 하는가; rival / controls: sham 쌍 {A, A′}(표본 잡음 null), 같은 분할로 적합한 코덱 무관 예측기(일정에서 코덱 계산), live-query-only 규칙, 정적 최선 K3-S20; contrast: (i) CPU 0 GPU-h: E-0127/E-0128 일정 코드에서 96 MB의 각 강등 시점 코덱이 (cap, 위치, 기존 배분)의 결정적 함수인지 확인. 결정적이면 이후 모든 비교에 같은 분할의 코덱 무관 예측기를 넣음. (ii) 개발 단위 = MATH train split 400문항 × 3 seed(verdict test 문항 미사용), 96 MB, 첫 binding 강등에서 A, B, A′ 세 생성을 16,384 cap까지(이후 강등은 공통 규칙으로 고정), finalize87, 무선택 문항도 분모에 포함, 문항 군집 paired H와 그 95% 구간; cost: 1,200행 × 3생성 × 18 GPU-s ≈ 18 GPU-h + 정적 K3-S20 1,200행 ≈ 6 GPU-h ≈ 24 GPU-h, 6 GPU에서 약 4 h; go if: H의 95% 상한 ≥3 이고 점추정 ≥1.5 → 상태별·통합·분할 통합·live-query 예측기를 MATH train 별도 분할로 고정한 뒤 1,600문항 contest; retire if: H의 95% 상한 <3 → 96 MB 첫 강등 행동군 퇴출(반복 정책에는 결론을 넓히지 않음); in between: 점추정 <1.5 이지만 상한 ≥3 이면 선택기 적합 없이 기록만 하고 미해결로 둠"}
```

```searches
searches: []
refs:
- {id: "github:NVIDIA/kvpress expected_attention_press.py", title: "kvpress/presses/expected_attention_press.py (cited by the other gate)", url: "https://github.com/NVIDIA/kvpress/blob/main/kvpress/presses/expected_attention_press.py", checked: "2026-12-15"}
```
