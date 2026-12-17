네. **arXiv:2612.12939의 후속 목표를 “압축된 recurrent state가 무엇을 오래 기억해야 하고, 무엇을 제때 지워야 하는가”로 잡는 게 좋겠습니다.** 기존 논문은 짧은 calibration이 오래 남는 정보의 중요도를 과소평가한다는 점을 보였습니다. Qwen3.5-2B-Base에서 GDN 채널을 50% 남겼을 때, 2K 보정 Fisher는 RULER-16K에서 67.56점으로 2K 원본 Fisher의 63.32점과 32K 원본 Fisher의 66.98점을 앞섰습니다. D1에서 보정식을 옮기는 실험은 이미 E-0138 B가 맡고 있습니다. 후속 논문의 질문은 **반복 반올림이 삭제되어야 할 정보까지 되살릴 때, precision을 어디에 줘야 하는가**입니다. [Beyond the Calibration Window, §3.3 및 Table 3](https://arxiv.org/html/2612.12939v1)

### 후보 1. 덮어쓰기 정확도를 보존하는 head별 precision 배분

Gated DeltaNet의 delta rule은 특정 키의 이전 값을 지우고 새 값을 쓰도록 설계됐습니다. 그런데 양자화된 두 상태가 같은 update를 받고도 rounding 경계의 반대편에 떨어지면, 실수 연산에서 줄어든 이전 값의 차이가 저장 후 다시 커질 수 있습니다. GGA+PW 논문은 같은 문제에서 이미 검증한 결론을 버리고 다시 확인하다 반복에 빠진 사례를 보고합니다. p71의 cap 집중도 함께 보면 이 메커니즘을 시험할 이유가 있습니다. 어느 쪽도 D1에서 오래된 값의 잔존이 실패를 일으켰다는 증거까지 제공하지는 않습니다. [Gated Delta Networks, §3.1](https://arxiv.org/html/2412.06464v3), [Low-Bit GDN Recurrent-State Quantization, §3.2 및 §6](https://arxiv.org/html/2610.39931v1), [observations.md](/login2-data/leesangjun/SJ/actquant/rloop/scouts/261217-2354-req-KSlo/pk/observations.md:346)

**수학.** 같은 새 입력을 받는 두 이력이 한 상태 좌표에서 \(x^\pm=b\pm0.1\Delta\)로 수축했다고 합시다. 간격 \(\Delta\)의 nearest rounding에서 \(b=0.5\Delta\)이면 저장 상태의 차이는 \(0.2\Delta\)에서 \(\Delta\)로 커집니다. \(b=\sqrt{0.15}\Delta\)이면 두 값이 같은 셀에 들어가 차이가 0이 됩니다. 두 경우의 평균 제곱 반올림 오차는 모두 \(0.16\Delta^2\)입니다. 따라서 같은 수축률과 같은 국소 제곱오차를 관측해도, 이전 값이 살아남는지는 rounding 경계에 대한 위치에 따라 달라집니다. 이 반례는 제곱 민감도가 같은 1차원 모델에서 gate 보정만으로 두 경우를 구분할 수 없음을 보입니다. 실제 GGA+PW에서는 scale 선택, clipping, FP8 큐를 포함한 **저장 전이 전체**가 검증 대상입니다. 다음 read에서 차이가 사라지거나 정답 선택에 닿지 않으면 이 반례는 D1의 배분 근거가 되지 않습니다.

**방법.** 같은 키에 \(A\)나 \(B\)를 기록한 뒤, 두 이력 모두에서 \(C\)로 정정하거나 기존 값을 유지하는 네 경로를 만듭니다. 같은 시점에 현재 값을 묻고, 정답과 가장 높은 오답 사이의 logit margin \(m\)을 잽니다. 값의 표기와 선택지 순서를 균형화합니다. 완성된 배분 \(p\)는 단위 \(i\)의 네 경로를 모두 맞힌 비율로 고릅니다.

\[
S(p)=\frac{1}{n}\sum_{i=1}^{n}
\mathbf 1\{\min_{r\in\{\mathrm{keep}\ A,\mathrm{keep}\ B,\mathrm{update}\ A,\mathrm{update}\ B\}}m_{ir}(p)>0\}.
\]

유지 경로도 맞혀야 하므로 이전 값을 일괄적으로 잊는 배분은 보상받지 못합니다. 후보는 공개 GGA 규칙에 기반한 byte-feasible 배분에서 출발합니다. 기록한 입력으로 각 head를 폭별로 codec replay하고, 정답 margin의 adjoint로 read 변화가 어느 방향으로 작용하는지 추정합니다. 이 추정은 동일 바이트의 head 간 폭 교환을 **제안**하는 데만 사용합니다. 선택은 W4 AWQ·K3·GGA+PW를 고정하고 실제 저장 전이를 쓰는 완성 배분의 \(S(p)\)로 합니다. lht1의 공통-prefix 오차 모델이 검증한 범위와 저비트에서 남긴 공백을 그대로 활용할 수 있습니다. [lht1_review_1.md](/login2-data/leesangjun/SJ/actquant/rloop/scouts/261217-2354-req-KSlo/pk/lht1_review_1.md:43)

**승부.** 7.00 MB 상태 예산에서 이 방법이 고른 한 배분을 E-0138 B와, 기존 E-0138 A/C/D 및 예산 내 GGA+PW 중 별도 개발 기록으로 미리 고정한 최강 배분에 붙입니다. 새 MATH 문항 240개에 같은 문항별 seed, 16,384 cap, `finalize87`을 적용합니다. **두 비교 모두 paired 정확도 차이의 동시 95% 하한이 0을 넘으면** D1의 state 기여로 채택합니다. 어느 한 비교에서 상한이 0 이하면 기존 승자를 유지하고 이 프레이밍을 접습니다. 특히 cap hit가 줄면서 오답 종료가 늘면 cap 가격은 개선될 수 있지만 이 방법은 이기지 못합니다. 이 승리는 **반복 양자화에 대한 후속 기여**를 뒷받침합니다. 원 논문의 pruning 자체를 개선했다는 주장은 2B·50% 채널·동일 calibration 비용에서 Corrected Fisher를 직접 이겨야 붙일 수 있습니다.

원 논문의 보정식과 Table 3은 확인했습니다. 원 논문 Eq. 9는 \(c(\tau_h/2,W)\)를 Fisher에 한 번 적용하며, E-0138 B의 Eq. 8 × \(c^2\)는 요청서에 명시된 quantization 이식입니다. E-0138 완료 결과와 p79 원자료, 새 verdict 문항의 실제 가용 수, 배분별 packed memory 및 stride-16 codec 동등성은 확인하지 못했습니다. 아래 표본수와 처리량은 설계 가정입니다. [Beyond the Calibration Window, Eqs. 8–9](https://arxiv.org/html/2612.12939v1), [request.md](/login2-data/leesangjun/SJ/actquant/rloop/scouts/261217-2354-req-KSlo/pk/request.md)

```gaps
gaps:
- title: "반복 양자화에서 덮어쓰기 정확도를 보존하는 precision 배분"
  root_question: "반복 저장되는 recurrent state의 precision은 정보의 수명뿐 아니라 이미 갱신된 값에 대한 선택을 보존하도록 배분해야 하는가?"
  contribution: "같은 메모리에서 이전 값의 잔존과 현재 값의 소실을 함께 시험해 고른 head별 폭이 decay-corrected Fisher와 최강 기존 배분을 이긴다면, recurrent-state 압축 설계자는 덮어쓰기 동작을 calibration에 포함한다."
  source_type: "bridge"
  source: "2612.12939 §3.3 Eqs. 7–9 및 Table 3은 직접 이식 대조군을 정한다. 2412.06464 §3.1을 빼면 선택적 삭제를 시험할 구조적 근거가 사라진다. 2610.39931 Fig. 2 및 §6을 빼면 이전 결론의 사용과 generation feedback을 잇는 외부 사례가 사라진다. observations.md:345–347을 빼면 실제 codec 경로와 cap을 보존해야 할 D1 근거가 약해진다. lht1_review_1.md:43–45를 빼면 저비트에서 선형화가 실패하는 구체적 범위와 replay 근거가 사라진다."
  thesis: "D1 state 및 deliverable: math. Calibration-window 보정을 반복 저장 중 발생하는 정보 갱신 실패까지 확장한다."
  hypothesis: "같은 수축률과 평균 제곱오차에서도 rounding 경계는 이전 이력의 영향을 0 또는 저장 격자 한 칸으로 만든다. head별 codec replay와 signed margin adjoint로 동일 바이트 교환을 제안하고, 네 편집·유지 경로를 모두 맞힌 비율 S로 완성 배분을 고른다. 이 배분은 같은 state bytes에서 B와 최강 기존 배분보다 fresh MATH 정확도가 높다."
  rival: "E-0138 B와, A/C/D 및 예산 내 공개 GGA+PW 규칙 중 별도 개발 기록으로 미리 고정한 최강 적격 배분. 동일 W4·K3·codec·폭 메뉴·packed runtime bytes와 공통 calibration GPU 상한을 사용한다. 수명 보정이나 cap 가격이 충분하면 새 배분은 두 comparator를 모두 이기지 못한다. cap 감소와 오답 종료 증가가 상쇄되는 결과도 rival과 양립한다."
  estimand: "두 대조군에 대한 paired MATH 정확도 차이 중 작은 값."
  poc: "수학은 scalar 반례를 검산한 뒤 고정 입력에서 GGA+PW의 실제 저장 전이를 대입한다. 동일 새 write를 주고 이전 상태만 교체하여 경계 진입과 다음 read의 signed effect를 확인한다. Scale 변화·clipping·큐 축출·K3·stride-16 동등성을 확인한다. 16개 합성 단위에서 고정 후보군의 단위별 oracle 성공률로 achievable S의 상한과 headroom을 먼저 확인한다. 별도 합성 64개 × 네 경로 × 최대 2,048 decode 위치로 8개 완성 후보를 전부 채점하고 한 계획을 잠근다. 이 뒤 새 MATH 240개 목표, 한 item당 한 paired seed, 세 계획, finalize87, cap 16,384. 실가용 수는 미확인. 동일 A100 또는 H200, 목표 약 4.2 GPU-h, 심사 arm 병렬 실행 시 dispatch 이후 약 3시간 목표. 큐를 포함한 4시간 charter cycle은 미검증."
  win_kill: "WIN은 두 paired 차이의 동시 95% 하한 > 0이며 D1 state 후보로 채택. KILL은 어느 하나의 동시 95% 상한 ≤ 0이며 해당 기존 배분 유지. 그 사이는 미결. 합성 점수와 cap만으로 채택하지 않는다."
  secondary: "정정 뒤 두 이력의 stale-option margin 차이, 유지 경로 정확도, 같은 새 입력 아래 queue 축출 전후의 state/read 차이, 그리고 자연 종료 오답과 cap hit. ZebraLogic 및 long-input 무손실은 D1 채택 후속 검증."
  arithmetic: "합성 경로는 8 × 80 × 4 × 2,048 = 최대 5.24M decode 위치. 2,000 tok/s 계획 가정에서 0.73 GPU-h이며 replay·adjoint·동등성·메모리 측정에 약 1.8 GPU-h를 별도 배정한다. Verdict는 arm당 최대 3.93M 토큰 또는 0.55 GPU-h, 세 arm 최대 1.64 GPU-h. 관측 throughput의 참고는 observations.md:185의 다른 120-item 엔진 비교다. Paired discordance 0.25는 외삽한 효과가 아닌 설계 가정이다. n=240이면 SE 약 3.2 pp, 두 비교 Bonferroni 양측 반폭 약 7.2 pp, 개별 비교의 80% 검출 차이 약 10 pp이며 동시 검정력은 contrast 간 상관에 따라 달라진다. 7.00 MB는 상태 예산이며 PW·metadata와 고정 길이의 전체 packed peak를 실측한다."
```

```searches
searches:
- {query: "2612.12939 Beyond the Calibration Window; 67.56; calibration-window correction", where: "arXiv", hits: ["arXiv:2612.12939 Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention"], open: "반복 low-bit writeback에서 이전 값의 잔존이 배분 순위를 바꾸는가"}
- {query: "Gated Delta Networks Improving Mamba2 with Delta Rule overwrite old values", where: "arXiv / OpenReview", hits: ["arXiv:2412.06464 Gated Delta Networks: Improving Mamba2 with Delta Rule"], open: "양자화된 저장 전이에서도 선택적 갱신이 보존되는가"}
- {query: "GGA PW Gated DeltaNet State Quantization repetition", where: "arXiv", hits: ["arXiv:2610.39931 Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows"], open: "동일 codec과 bytes에서 head별 폭 선택으로 갱신 실패를 줄일 수 있는가"}
refs:
- {id: "arXiv:2612.12939", title: "Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention", url: "https://arxiv.org/html/2612.12939v1", checked: "2026-12-17"}
- {id: "arXiv:2412.06464", title: "Gated Delta Networks: Improving Mamba2 with Delta Rule", url: "https://arxiv.org/html/2412.06464v3", checked: "2026-12-17"}
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931v1", checked: "2026-12-17"}
papers:
- {id: "arXiv:2612.12939", title: "Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention", date: "2026-12", result: "2K Corrected Fisher 67.56 vs 2K Fisher 63.32 vs 32K Fisher 66.98", assumption: "근사 지수 감쇠, 평균적으로 작은 교차항, decay 조정 2차 모멘트의 위치 정상성", endpoint: "Qwen3.5-2B-Base, 50% GDN 채널, RULER-16K", open: "반복 양자화와 자유 생성 정확도로의 이식", contradicts: ""}
- {id: "arXiv:2412.06464", title: "Gated Delta Networks: Improving Mamba2 with Delta Rule", date: "2024-12", result: "gate의 전역 감쇠와 delta rule의 선택적 갱신을 하나의 recurrence에 결합", assumption: "수식의 실수값 상태 전이", endpoint: "recurrence 분석, retrieval 및 LM 실험", open: "저비트 저장 후 갱신 성질의 보존", contradicts: ""}
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", date: "2026-10", result: "PW와 GGA 조합에서 비정상 종료 감소. Fig. 2는 같은 문제와 seed의 재확인 및 반복 사례를 제시", assumption: "논문의 codec과 100K 평가·종료 규칙", endpoint: "Qwen3.5 reasoning 정확도, 생성 길이와 종료 유형", open: "write의 유지·읽기와 stalled reasoning 사이의 인과 경로", contradicts: ""}
```