독립 판단은 **rwe1의 clamped 배포 선택기는 PARK하고, 직접 측정한 \(C_w\)에는 현 가설의 마지막 판정 기회를 한 번만 주는 것**이다. 허용된 네트워크 stride 16에서 실제 GGA+PW 토큰별 쓰기를 재현하고, 16K 한 스트림에서 계측과 동일 계획 대조를 검증한다. 그 관문을 통과하면 점수를 동결해 p4의 잠긴 정확도 패널에서 한 번 판정한다. 이 결과가 바꿀 결정은 G-80에서 \(C_w\)로 **새로운 동일 저장 비트 계획을 고를 가치가 있는가**이다. 계측과 판정은 남은 7.7 GPU-h 안에 끝낼 수 있을 때만 진행한다. [측정 사실](facts.md) · [p4 판정 규칙](files/p4.md) · [헌장](CHARTER.md)

**새 경로가 해결하는 범위.** code74는 3-bit 상태 계획을 읽고, stride-16 continuation 안에서 fused decode를 토큰마다 적용하며 PW 큐를 넘긴다. 따라서 이 경로에서 계획별 \(C_w\)를 직접 재면 clamped-to-live 전달이나 prefill-only 쓰기 주기의 보정 없이 그 경로의 순위를 얻을 수 있다. 배포 네트워크의 토큰별 실행과 같은 순위를 낸다는 근거는 여전히 필요하다. p74의 짧은 동일 입력 비교에서 정규화 차이는 1-ulp 대조와 비슷하게 증폭됐고, 전체 모델에서는 상류 청크 실행 차이도 겹쳤다. 2K 구간의 실행 시간과 세 계획의 JSD 순위로 16K \(C_w\)의 정밀도나 비용을 추정하기 어렵다. 스모크에서 실제 dispatch와 큐 carry, post-`out_proj` 캡처, 공통 FP32-state 참조의 토큰별 loss adjoint를 확인하고, 정확 반복과 승인된 연산을 보존하는 rounding 대조로 **계획 간 점수 차이와 같은 단위**의 변동폭을 재야 한다. [code74](files/fq125_code74.py) · [p74](files/p74.md) · [목표 합의](files/target_agreement.md)

**기여와 중단 기준.** STEPQuant는 이미 고정 입력에서의 누적 readout 오차와 교차항을 다룬다. GGA Eq. 8은 writeback adjoint를 쓰는 가장 강한 현행 배정 비용이며, PACE의 cadence 결과는 독립 주입 가정 아래의 비교점이다. C의 순위 차이만으로 얻는 것은 replay 진단이다. B가 통과하면 실제 codec에서 누적된 signed readout에 loss sensitivity를 적용하는 점수가, 동일 조건의 unweighted 오차·clean-snapshot 전파·2K/16K Eq. 8·장기 기억 폭 규칙보다 정확도 순위를 더 잘 예측한다는 소급 근거가 생긴다. 이 비교도 차이의 원인을 교차항 하나로 특정하지는 못한다. **유효한 계측과 대조를 통과한 뒤 동결 점수의 Spearman이 p4의 210쌍에서 0.64 이하이면, 이 정의의 \(C_w\)를 상태 배정 점수로 종료한다.** 0.64 초과 0.91 미만이면 소급 패널에서 미결이다. 0.91 이상이면서 paired plan-bootstrap으로 incumbent 대비 개선을 확인해야 신규 계획으로 넘어간다. 21개 중 11개가 Eq. 8로 만들어졌으므로 비-Eq. 8 부분집합도 함께 보고한다. [유도](files/derivation.md) · [Frontier](frontier.md) · [p4](files/p4.md)

**Portfolio와 검증 범위.** B는 위 조건에서 기존 가설의 판정 단계이고 C는 그 안에 포함할 수 있는 계측 관문이다. 둘을 별개 후속 가설로 열 근거는 없다. A의 새 메커니즘을 바로 시작하면 기록상 연속 네 번째 state 첫 테스트가 된다. D에 해당하는 KV는 밖에서 검토할 후보지만, E-0137 이후 첫 테스트가 없었고 현재 기록에는 게이트를 통과한 설계가 없다. G-81의 state 우선순위는 현 state 판정을 먼저 닫는 근거다. B 또는 C가 실제로 네트워크 stride 1을 요구하면 D-144 위반이며, 제시된 stride-16 설계에는 그 위반이 없다. 실행한다면 D-145의 한 항목 스모크와 D-147의 gs15 우선·Slurm 병행을 적용한다. `grounding.md`, 원본 논문, 실제 launcher/dispatch 로그, 잠긴 원본 계획과 채점 데이터, 전체 최근 여섯 첫 테스트 및 후속 가설 원장은 확인하지 못했다. 16K 계측 비용과 정밀도도 미검증이다. [결정 기록](decision.md) · [지시 기록](directives.md) · [리뷰](files/review_3.md)

```decision_review
own: {choice: "clamped 배포 선택기는 PARK하고, 16K 스모크가 유효하면 직접 C_w의 잠긴 정확도 판정을 한 번 완료", why: "G-80에서 C_w가 신규 동일 저장 비트 계획을 고를 근거가 되는지 결정한다. 계측·대조·패널 판정을 남은 7.7 GPU-h로 제한한다."}
ranking: [B, C, A, D]
reasons:
  B: "G-80의 GGA Eq. 8 행을 직접 겨룬다. 기존 가설의 판정 단계로서 소급 통과 시 신규 계획 시험을 열며, post-out_proj 및 adjoint 계측과 동일 계획 대조가 필요하다. 총 7.7 GPU-h 상한."
  C: "G-80에서 실제 codec의 순위 차이가 대조 변동폭을 넘는지 보는 소규모 계측 관문이다. 다른 순위만으로 정확도 우위나 새 방법의 기여를 판단할 수 없고, 같은 가설에 별도 시작을 쓰면 판정이 지연된다."
  A: "PARK 자체는 타당하다. 후속 state 후보는 같은 16K에서 PACE의 감쇠와 delta-rule erase·readout 민감도를 결합해 폭 교환의 부호를 예측하는 비용이다. 기존 GGA/STEPQuant보다 나은 동결 예측과 별도 게이트가 필요하며, 유도·리뷰 및 검정 비용은 미산정이다."
  D: "E-0137 이후 대기 중인 KV 목표에서 DEFECT의 key 중심 배정이 fixed-W4 hybrid의 K/V 폭 교환까지 예측하는지 검토할 수 있다. 첫 테스트 설계와 비용이 미확정이고, 지금 전환하면 state 우선 판정이 열린 채 남는다."
violations:
  - {option: A, rule: "Portfolio", line: "before a fourth discretionary start on one topic within the last six first tests, the next start goes to a qualified first test of the longest-waiting goal (the user's parallel goals first; if none qualifies, the next batch is scoped to that goal)."}
missing:
  - "p4 통과 뒤의 G-80 채택 시험을 명시한다. 보류한 일반 텍스트에서 절차를 동결하고, Eq. 8 독립 신규 후보 풀에서 같은 DP·W4·K3·GGA+PW와 같은 상태 저장 비트로 계획을 고른다. 신선한 MATH와 ZebraLogic의 paired 정확도 우위 및 별도 장문 입력 무손실을 검정한다. codec 메타데이터와 실제 peak를 확인하고, 추후 joint D1은 최강 fixed split 및 공개 경쟁법과 동일 peak에서 판정한다. 근거는 CHARTER §1.1, D-143/D-144, files/p4.md."
  - "현 state 가설을 닫은 뒤 Portfolio 차례에 대비해, 대기 중인 KV 목표의 DEFECT 행에서 보류 K/V 폭 교환을 가르는 첫 테스트를 게이트에 올린다. 적격 설계가 아직 없으면 다음 배치를 그 목표에 맞춰 범위 설정한다. 근거는 frontier.md와 decision.md의 E-0137 기록."
```