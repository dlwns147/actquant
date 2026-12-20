**Quad는 우리 방법으로 이름 붙일 만합니다.** 논문에서 주장할 기여는 **2비트 GatedDeltaNet 상태를 반복 저장할 때, 쓰기 횟수의 이차식과 좌표 해시로 위상을 재생성하는 감산 디더 코덱**입니다. 감산 디더, 시드로 디더를 재생성하는 방법, 순환 상태에 Weyl 디더를 쓰는 방법에는 각각 선행연구가 있습니다. 확인한 문헌에서는 이 세 요소를 결합한 같은 코덱을 찾지 못했습니다. [구현 기록](E-0170_p1.md) · [가장 가까운 선행연구](https://arxiv.org/html/2609.39185)

## 황금비 디더와 무엇이 다른가

공개 논문 *Low-Discrepancy Dither for Quantized Recurrent State Caches*는 \(u_t=\{o_i+t\alpha\}\), \(\alpha\simeq0.618\)을 **올림 임계값**으로 쓰고, 읽을 때는 고정 격자의 코드값을 복원합니다. Quad는 \(d_t=\{t^2\alpha+t\psi_i\}-1/2\)를 써서 양자화 직전에 \(\Delta d_t\)를 더하고, 읽을 때 같은 값을 뺍니다. \(\psi_i\)는 레이어·헤드·행·열 좌표에서 재생성합니다. 따라서 공개 방식과 quad의 비교에서는 **읽을 때 빼는 연산과 시간 위상**이 함께 바뀝니다. 두 방식 모두 황금비에서 온 상수를 씁니다. [공개 논문 §4](https://arxiv.org/html/2609.39185) · [구현 기록](E-0170_p1.md)

E-0170에서 quad는 iid 감산 디더보다 MATH **+4.41 pp** [2.53, 6.29], ZebraLogic **+6.04 pp** [3.02, 9.07] 높았습니다. DB7 최근접 반올림 대비로는 MATH +16.29 pp, ZebraLogic +2.29 pp였고, ZebraLogic의 구간은 0을 포함했습니다. MATH에서는 정답 처리에 영향을 주는 16,384토큰 상한 도달률이 크게 줄었고, 완료된 응답의 정답률은 비슷했습니다. E-0175의 HX1017 설정에서는 공개 Weyl과 일반 SR이 MATH에서 최근접 수준이었고, quad보다 각각 11.24 pp와 10.43 pp 낮았습니다. E-0180은 공개 위상을 유지하고 읽을 때도 빼는 직접 비교를 **계획**한 기록입니다. [E-0170 결과](E-0170_fin.md) · [E-0175 결과](E-0175_report.md) · [E-0180 계획](E-0180_plan.md)

## 선행연구와 논문에서 주장할 범위

| 계열 | Quad와의 관계 |
|---|---|
| 고전 디더 | Roberts(1962)는 영상 부호화에 의사난수를 썼고, Schuchman(1964)은 양자화 오차를 입력과 독립으로 만들 수 있는 디더 조건을 제시했습니다. Gray–Stockham(1993)은 감산·비감산 디더를 체계화했고, Wannamaker 등(2000)은 비감산 디더에서 제어할 수 있는 오차 모멘트를 분석했습니다. [Roberts](https://doi.org/10.1109/tit.1962.1057702) · [Schuchman](https://doi.org/10.1109/tcom.1964.1088973) · [Gray–Stockham](https://ieeexplore.ieee.org/document/256489/) · [Wannamaker 등](https://doi.org/10.1109/78.823976) |
| Universal quantization과 공유 시드 | Ziv(1985), Zamir–Feder(1992)는 universal quantization과 무작위 균일·격자 양자화의 선행연구입니다. Agustsson–Theis(2020)는 신경 압축의 추론 단계에서 균일 잡음 채널을 구현했고, UVeQFed는 송신기와 수신기가 공유 시드로 같은 디더를 생성하고 수신기에서 뺀다고 명시합니다. [Ziv](https://doi.org/10.1109/tit.1985.1057034) · [Zamir–Feder](https://doi.org/10.1109/18.119699) · [Agustsson–Theis](https://proceedings.neurips.cc/paper/2020/file/92049debbe566ca5782a3045cf300a3c-Paper.pdf) · [UVeQFed §III](https://arxiv.org/pdf/2006.03262) |
| 반복 계산과 피드백 | Gupta 등(2015)은 저정밀 훈련에 SR을 사용했고, Croci 등(2022)은 작은 업데이트가 사라지는 현상과 반복 계산에서의 SR 오차를 정리했습니다. 감산 디더를 양자화된 **피드백 제어계**에 적용한 2016년 논문도 있습니다. ΣΔ의 루프 내 디더와 압축 잔차를 다음 단계에 돌려주는 error feedback도 기존 방법입니다. [Gupta 등](https://proceedings.mlr.press/v37/gupta15.html) · [Croci 등](https://pmc.ncbi.nlm.nih.gov/articles/PMC8905452/) · [감산 디더 피드백 제어](https://www.jstage.jst.go.jp/article/iscie/29/5/29_225/_article/-char/en) · [ΣΔ 디더](https://joshreiss.github.io/documents/2003/ReissSandler-2003-AES115.pdf) · [EF-SGD](https://proceedings.mlr.press/v97/karimireddy19a.html) |
| Weyl과 이차 위상 | \(\{n^2\alpha\}\)의 균등분포는 Weyl(1916)의 다항식 정리에 포함됩니다. 2609.39185는 재인코딩되는 순환 상태에 저불일치 **선형** 임계값을 쓰며, 좌표별 증분도 비교합니다. 확인한 원문에서는 쓰기마다 증분이 바뀌는 이차 위상을 감산 복원에 결합한 사례를 찾지 못했습니다. [Weyl](https://link.springer.com/article/10.1007/BF01475864) · [순환 상태 Weyl 논문](https://arxiv.org/html/2609.39185) |
| 2025–26년 상태·KV 압축 | Quamba2는 Mamba 상태를 양자화하고, LeapQuant는 선형 어텐션의 상태 재양자화 주기를 늘립니다. LeapQuant의 비교에서는 SR이 INT8 재생을 발산시킨 경우도 있습니다. *Preserving Updates*는 저랭크 버퍼와 재격자화에 따른 업데이트 손실을 다루고, GGA+PW는 quad가 올라가는 GDN 상태 코덱의 직접 기반입니다. KIVI와 TurboQuant는 KV 캐시 압축의 인접 연구입니다. 저장된 KV를 읽는 경로와 복원된 상태가 다음 갱신의 입력으로 돌아오는 경로는 오차가 전파되는 방식이 다릅니다. [Quamba2](https://arxiv.org/html/2503.22879) · [LeapQuant](https://arxiv.org/html/2609.38166) · [Preserving Updates](https://arxiv.org/html/2610.15709) · [GGA+PW](https://arxiv.org/html/2610.39931) · [KIVI](https://arxiv.org/abs/2402.02750) · [TurboQuant](https://arxiv.org/abs/2504.19874) |

Roberts, Schuchman, Gray–Stockham, Ziv, Zamir–Feder의 원문 전문은 미확인입니다. 서지와 열람 가능한 초록을 확인했고, 고전 결과는 열람 가능한 후속 원문과 대조했습니다. **감산 디더를 피드백에 쓴 선례는 있습니다.** 확인한 범위에서 남는 신규성은 **LLM의 재인코딩되는 2비트 GDN 상태에 적용한 구체적인 위상·복원 설계와 그 실증**입니다. 최초성, 일반적인 안정성 보장, iid 대비 보편적 우위는 현재 근거 범위를 벗어납니다. 내부 기록상 Gemini가 선형 감산안을 제안했고, Codex가 고정 증분의 드리프트를 지적해 iid를 제안했으며, 재생 기록은 이차 위상을 Claude의 수정안으로 기록합니다. 디더 배열은 저장하지 않지만 구현은 레이어별 쓰기 카운터에 시퀀스당 96바이트를 쓰고, 공용 코드 경로에 quad가 읽지 않는 4바이트 시드도 둡니다. [Gemini 제안](gemini_scout.md) · [Codex 검토](review_codex.md) · [초기 재생](E-0170_replay.md) · [구현 메모리 내역](E-0170_p1.md)

## 선형은 왜 밀리고, quad는 왜 iid를 이길 수 있나

**PI의 일정한 쓰기 잔차 유도는 고정 격자·클리핑 없는 구간에서 맞습니다.** 격자 간격을 \(\Delta\), 최근접 정수 반올림을 \(R\)이라 두고, 직전 복원값을 \(\hat x_{t-1}=\Delta(n_{t-1}-d_{t-1})\)라 씁니다. 현재 양자화 전 값이 \(x_t=\hat x_{t-1}+\Delta b_t\)라면, 오차는

\[
\frac{\hat x_t-x_t}{\Delta}
=R(b_t+d_t-d_{t-1})-(b_t+d_t-d_{t-1}).
\]

우변의 톱니 함수는 주기가 1입니다. 선형 위상의 실제 차이는 랩어라운드에 따라 \(\alpha\) 또는 \(\alpha-1\)이지만, 둘은 같은 잔차를 냅니다. 쓰기가 없는 \(b_t=0\)이면 \(\alpha\simeq0.618\)에서 매번 **\(+0.382\Delta\)**, 반대 기울기에서는 **\(-0.382\Delta\)**입니다. 작은 \(b_t\)가 반올림 경계를 넘지 않으면 \(b_t\)에 따른 보정은 생겨도 같은 방향의 이동이 유지됩니다. 보존율 \(a\)가 1에 가까운 성분에서는 일정한 오차 \(e\)가 \(e(1-a^N)/(1-a)\)만큼 누적될 수 있습니다. 이 유도는 선형 감산안의 드리프트 방향을 설명합니다. 두 번의 클램프와 매번 다시 맞추는 스케일이 있는 실제 코덱에서 재생 오차가 폭증하는 크기까지 이 식에서 나오지는 않습니다. 고정 위상도 초기 재생에서 발산했는데, 고정 격자의 무갱신 식에서는 잔차가 0입니다. [PI 유도](E-0180_plan.md) · [강제 재생](E-0170_replay.md)

**Quad에서는 위상의 값보다 연속 위상의 차이가 중요합니다.** \(d_t-d_{t-1}\equiv(2t-1)\alpha+\psi_i\pmod 1\)이므로, 무갱신 모형에서 잔차는 일정한 힘 대신 회전 수열에 톱니 함수를 적용한 값입니다. 이상적인 무리수 위상에서는 잔차의 장기 평균이 0입니다. 황금비 계열의 회전은 이 모형에서 유한 구간 부분합도 \(O(\log N)\)으로 제어할 수 있습니다. 이상적인 iid 감산 디더에서는 클리핑이 없을 때 매 쓰기의 조건부 평균 오차가 0이고 분산은 \(\Delta^2/12\)입니다. \(a=1\)일 때 누적 RMS는 \(\Delta\sqrt{N/12}\)입니다. 느린 상태 성분이 짧은 구간의 누적 오차에 민감하다면, 이 차이가 quad의 우위를 설명할 후보입니다. 실제 구현은 32비트 모듈러와 상위 24비트를 쓰는 주기 수열이고, 실제 상태에서는 갱신·스케일·클리핑이 위상 이력과 얽힙니다. 따라서 이상화한 상쇄율이나 재생 MSE에서 MATH·ZebraLogic 점수 차이를 바로 도출할 수는 없습니다. [Weyl 정리](https://link.springer.com/article/10.1007/BF01475864) · [정수 구현](E-0170_p1.md) · [평가 결과](E-0170_fin.md)

**가장 싼 반증은 CPU 스칼라 확인 뒤, 기존 캡처 하나에서 기울기 부호만 뒤집는 것입니다.** 먼저 같은 고정 격자와 내부 시작점에서 몇 번만 재인코딩해 \(\pm0.382\Delta\)를 확인합니다. 실제 2비트 격자는 금방 끝에 닿으므로, 긴 부분합은 클리핑 없는 스칼라에서 따로 확인합니다. 그다음 하나의 기존 캡처에서 같은 초기 상태·좌표 오프셋·스케일 정책으로 감산 선형 \(+\alpha\), 감산 선형 \(-\alpha\), quad, iid를 돌립니다. 공통으로 스케일 변화와 실제 갱신이 작고 클리핑이 없는 구간을 골라, **부호 있는 쓰기 오차**와 32·128쓰기 누적합을 비교하면 됩니다. 선형의 부호가 기울기를 따라 뒤집히지 않거나, quad가 iid보다 누적합을 줄이지 못하면 각각의 설명을 약화시킵니다. 첫 쓰기에서 현재 quad는 모든 좌표가 \(d_0=-1/2\)이므로, quad 대 iid 비교에는 첫 위상을 맞춘 대조군도 두는 편이 좋습니다. 이 확인에는 생성 벤치마크가 필요 없습니다. [캡처와 기준선](E-0170_replay.md) · [초기 위상 구현](E-0170_p1.md)

## 더 싼 위상 후보

- **먼저 현재 수식을 그대로 싸게 계산할 수 있습니다.** \(t^2\alpha\)는 쓰기 횟수를 공유하는 원소끼리 한 번 계산할 수 있고, 한 원소의 읽기·쓰기 경로는 같은 \(\psi_i\)를 씁니다. 두 경로에서 해시 계산을 공유할 수 있는지 커널에서 확인할 가치가 있습니다. 현재 기록의 상태 커널 시간은 최근접 21.0 ms, iid 26.4 ms, quad 29.6 ms입니다. [커널 측정](E-0170_p1.md)
- **수식을 바꾼다면 Kronecker 수열을 위상 자체보다 위상 증분에 쓰는 쪽이 이 유도에 맞습니다.** 증분을 \(\{s_0+t\beta\}\)로 주고 누적하면 닫힌식은 \(p_t=\{p_0+t s_0+\beta t(t-1)/2\}\)입니다. Quad와 같은 계열이면서 초기 위상, 증분 회전, 공간 오프셋을 별도로 비교할 수 있습니다. R2는 공간 오프셋 후보로 쓸 수 있지만, 각 좌표의 시간 위상을 선형으로 두면 그 좌표의 쓰기 잔차는 여전히 일정합니다. R2 저자 페이지는 열람하지 못했고, 공개 Weyl 논문의 2차원 오프셋 구현은 본문에서 확인했습니다. [R2 저자 페이지, 미확인](https://extremelearning.com.au/unreasonable-effectiveness-of-quasirandom-sequences/) · [Weyl 논문의 공간 오프셋](https://arxiv.org/html/2609.39185)
- **Blue noise와 error diffusion은 비교 대상으로 가치가 있습니다.** Blue noise를 쓴다면 위상 히스토그램보다 **증분이 만드는 쓰기 잔차의 저주파 에너지**를 봐야 합니다. Error diffusion은 직전 잔차를 다음 쓰기에 보상한다는 점에서 누적 오차를 직접 겨냥하지만, 잔차 저장과 갱신 비용이 듭니다. GDN에서는 저랭크 잔차 버퍼가 이미 가까운 비교점입니다. [시공간 blue noise](https://research.nvidia.com/publication/2022-07_spatiotemporal-blue-noise-masks) · [GDN 저랭크 잔차 버퍼](https://arxiv.org/html/2610.15709)