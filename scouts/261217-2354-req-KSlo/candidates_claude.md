# Candidates (batch 261217-2354-req-KSlo; order random; source hidden)

## K1
```gaps
gaps:
- title: "Error-lifetime pricing for per-token re-quantized recurrent state: direction/read/erasure-aware lifetime and target-length-resolved prices instead of a gate-only exponential correction"
  root_question: "When recurrent state is re-quantized every token, is a head's long-generation cost set by its gate decay (as the analytic memory-length correction of 2612.12939 assumes) or by the lifetime of the injected error direction under delta-rule erasure, read alignment and downstream layers, and does pricing it per target output length change the allocation?"
  contribution: "Per-token state quantization error accumulates as T^2 / T*tau (not a one-time removal), and its lifetime is not the gate's; one long adjoint pass prices every head x width for any target length, and the length-matched plan beats the gate-corrected short-window plan at equal state bytes on capped long generation. Hybrid-model quantizers would stop transferring pruning corrections."
  source_type: "bridge (our observation x a paper's account)"
  source: "arXiv:2612.12939 §3.3/Eq. 9 + Table 3 (gate-only exponential correction, pruning); lht1 derivation (review_1 valid: tau depends on direction/read/downstream, T^2 vs T*tau); p73 (+17.9 from layers 10-17 swap); p72/p76 (long-trace JSD orders plans, 2K WikiText does not); p29 (Eq. 8 2K Spearman 0.93 with gate memory length)."
  thesis: "D1 state method; new: lifetime of quantization error in gated delta recurrences"
  hypothesis: "price_h,w(T) = lht1 C_T from one reference forward + one chunked adjoint on long non-bench traces; allocation = DP minimizing E_{T~p(T)} sum_h price_h,w(T) under the bit budget. Prediction differing from 2612.12939: adjoint-measured tau and gate tau disagree for heads with strong erasure or misaligned read, rank changes concentrated in layers 10-17; the plan shifts with p(T)."
  rival: "2612.12939's correction on 2K Eq. 8 (E-0138 arm B), same bytes, same codec; under it B >= C on capped MATH; our WIN excludes B >= C."
  estimand: "paired accuracy difference C - B on capped MATH at 4.45 bits/value, K3, split by output length"
  poc: "existing E-0138 arms B and C (fresh120 dev, seeds 6-9), plus per-head gate-tau vs adjoint-tau comparison on the 24 p76 traces from C's pass (no extra GPU); ~8 GPU-h already budgeted."
  win_kill: "WIN: C > B by > 2 SE, not worse on short items -> confirmatory prereg on untouched items; KILL: B >= C -> the analytic correction suffices, our contribution narrows to the quantization transfer and the KV x state term."
  secondary: "where the tau disagreement sits (layers, erasure strength b_t, read alignment)"
  arithmetic: "C's chunked adjoint on 24 x 16K traces ~2-4 GPU-h; dev accuracy per plan 120 items x 4 seeds; paired SE ~2 points from p73-sized effects (source: p73 swap)."
```

## K2
- title: 반복 양자화에서 덮어쓰기 정확도를 보존하는 precision 배분
- root_question: 반복 저장되는 recurrent state의 precision은 정보의 수명뿐 아니라 이미 갱신된 값에 대한 선택을 보존하도록 배분해야 하는가?
- contribution: 같은 메모리에서 이전 값의 잔존과 현재 값의 소실을 함께 시험해 고른 head별 폭이 decay-corrected Fisher와 최강 기존 배분을 이긴다면, recurrent-state 압축 설계자는 덮어쓰기 동작을 calibration에 포함한다.
- source_type: bridge
- source: 2612.12939 §3.3 Eqs. 7–9 및 Table 3은 직접 이식 대조군을 정한다. 2412.06464 §3.1을 빼면 선택적 삭제를 시험할 구조적 근거가 사라진다. 2610.39931 Fig. 2 및 §6을 빼면 이전 결론의 사용과 generation feedback을 잇는 외부 사례가 사라진다. observations.md:345–347을 빼면 실제 codec 경로와 cap을 보존해야 할 D1 근거가 약해진다. lht1_review_1.md:43–45를 빼면 저비트에서 선형화가 실패하는 구체적 범위와 replay 근거가 사라진다.
- thesis: D1 state 및 deliverable: math. Calibration-window 보정을 반복 저장 중 발생하는 정보 갱신 실패까지 확장한다.
- hypothesis: 같은 수축률과 평균 제곱오차에서도 rounding 경계는 이전 이력의 영향을 0 또는 저장 격자 한 칸으로 만든다. head별 codec replay와 signed margin adjoint로 동일 바이트 교환을 제안하고, 네 편집·유지 경로를 모두 맞힌 비율 S로 완성 배분을 고른다. 이 배분은 같은 state bytes에서 B와 최강 기존 배분보다 fresh MATH 정확도가 높다.
- rival: E-0138 B와, A/C/D 및 예산 내 공개 GGA+PW 규칙 중 별도 개발 기록으로 미리 고정한 최강 적격 배분. 동일 W4·K3·codec·폭 메뉴·packed runtime bytes와 공통 calibration GPU 상한을 사용한다. 수명 보정이나 cap 가격이 충분하면 새 배분은 두 comparator를 모두 이기지 못한다. cap 감소와 오답 종료 증가가 상쇄되는 결과도 rival과 양립한다.
- estimand: 두 대조군에 대한 paired MATH 정확도 차이 중 작은 값.
- poc: 수학은 scalar 반례를 검산한 뒤 고정 입력에서 GGA+PW의 실제 저장 전이를 대입한다. 동일 새 write를 주고 이전 상태만 교체하여 경계 진입과 다음 read의 signed effect를 확인한다. Scale 변화·clipping·큐 축출·K3·stride-16 동등성을 확인한다. 16개 합성 단위에서 고정 후보군의 단위별 oracle 성공률로 achievable S의 상한과 headroom을 먼저 확인한다. 별도 합성 64개 × 네 경로 × 최대 2,048 decode 위치로 8개 완성 후보를 전부 채점하고 한 계획을 잠근다. 이 뒤 새 MATH 240개 목표, 한 item당 한 paired seed, 세 계획, finalize87, cap 16,384. 실가용 수는 미확인. 동일 A100 또는 H200, 목표 약 4.2 GPU-h, 심사 arm 병렬 실행 시 dispatch 이후 약 3시간 목표. 큐를 포함한 4시간 charter cycle은 미검증.
- win_kill: WIN은 두 paired 차이의 동시 95% 하한 > 0이며 D1 state 후보로 채택. KILL은 어느 하나의 동시 95% 상한 ≤ 0이며 해당 기존 배분 유지. 그 사이는 미결. 합성 점수와 cap만으로 채택하지 않는다.
- secondary: 정정 뒤 두 이력의 stale-option margin 차이, 유지 경로 정확도, 같은 새 입력 아래 queue 축출 전후의 state/read 차이, 그리고 자연 종료 오답과 cap hit. ZebraLogic 및 long-input 무손실은 D1 채택 후속 검증.
- arithmetic: 합성 경로는 8 × 80 × 4 × 2,048 = 최대 5.24M decode 위치. 2,000 tok/s 계획 가정에서 0.73 GPU-h이며 replay·adjoint·동등성·메모리 측정에 약 1.8 GPU-h를 별도 배정한다. Verdict는 arm당 최대 3.93M 토큰 또는 0.55 GPU-h, 세 arm 최대 1.64 GPU-h. 관측 throughput의 참고는 observations.md:185의 다른 120-item 엔진 비교다. Paired discordance 0.25는 외삽한 효과가 아닌 설계 가정이다. n=240이면 SE 약 3.2 pp, 두 비교 Bonferroni 양측 반폭 약 7.2 pp, 개별 비교의 80% 검출 차이 약 10 pp이며 동시 검정력은 contrast 간 상관에 따라 달라진다. 7.00 MB는 상태 예산이며 PW·metadata와 고정 길이의 전체 packed peak를 실측한다.
