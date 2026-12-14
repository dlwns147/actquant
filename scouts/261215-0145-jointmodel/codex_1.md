가장 우선할 질문은 **KV를 정밀하게 읽도록 복구한 뒤에도, 그전에 KV를 낮은 정밀도로 읽은 영향이 GDN 상태에 남아 다음 비트 배분을 바꾸는가**입니다. 가장 가까운 공동 연구는 고정 토큰으로 1,024단계까지 손실을 확인했습니다. 12월 9일 이후 공개된 Downshift는 실행 중 KV 정밀도를 바꾸고, Premix는 재사용할 프리픽스의 두 캐시를 함께 관리합니다. 활성 KV와 상태를 함께 양자화할 때 장문 추론의 배분 순위가 어떻게 바뀌는지는 여전히 열린 비교입니다. [공동 양자화 연구 §4.2·§6.7](https://arxiv.org/html/2611.38968v1), [Downshift](https://arxiv.org/abs/2612.18060), [Premix](https://arxiv.org/abs/2612.17776)

세 질문은 하나의 전이식에서 출발합니다. GDN 헤드의 양자화 전 쓰기를 \(A_tS_{t-1}+B_t\)로 두면, \(A_t=\alpha_t(I-\beta_t k_tk_t^\top)\), \(B_t=\beta_t k_tv_t^\top\)입니다. 아래에서 \(\Delta\)는 동일한 W4 가중치의 고정밀 캐시 실행과의 차이이고, \(\epsilon\)은 실제 코덱의 저장 잔차입니다.

\[
\begin{aligned}
\Delta S_t &=
  \widehat A_t\Delta S_{t-1}
  +(\widehat A_t-A_t)S_{t-1}
  +(\widehat B_t-B_t)+\epsilon^S_t,\\
\Delta K_j &= \widehat k_j-k_j+\epsilon^K_j,\qquad
\Delta V_j = \widehat v_j-v_j+\epsilon^V_j,\\
\widehat o_t &=
  \operatorname{softmax}\!\left(\widehat q_t\widehat K_{\le t}^{\top}/\sqrt d\right)
  \widehat V_{\le t}.
\end{aligned}
\]

KV를 읽어 바뀐 은닉값은 하류 GDN의 \(A_t,B_t\)를 바꿀 수 있습니다. 반대로 상태를 읽어 바뀐 은닉값은 하류 attention의 질의와 새 KV 쓰기를 바꿀 수 있습니다. 샘플링에서 토큰이 갈라지면 그 토큰이 다음 전이의 입력이 됩니다. 이 식은 세 경로에서 어느 값을 고정하거나 복구해야 경쟁 설명을 구별할 수 있는지 정합니다. [GDN 전이와 저장 오차](https://arxiv.org/html/2611.38968v1), [하이브리드 층간 정보 전달](https://arxiv.org/html/2612.01267v2)

공통 판정은 W4 AWQ 고정 Qwen3.5-4B에서 합니다. 출력이 자라는 동안 96·128·160 MB 각 상한을 지키는 공동 스케줄을 하나의 후보 탐색에서 평가합니다. 가장 가까운 선행 시도는 `areas.md`의 E-0121과 E-0128입니다. 이 결과로 후보의 우위를 가정하지 않고, 선택법을 만들기 전에 허용된 후보군의 사후 최선 성능부터 확인합니다. 실용 차이의 초깃값은 **배분 우선순위가 바뀌고 MATH 정답률 차이가 2%p 이상**인 경우로 제안합니다. 이 값은 문헌에서 가져온 기준이 아닙니다. 상한별·과제별 정답률, 생성 토큰 수와 종료 유형, 각 개입이 예측한 로짓 변화를 함께 봅니다. 개입으로 얻은 진단과 실제 스케줄의 성능 판정을 구분합니다. 실제 비교에는 최선의 정적 셀, KIVI g128 + GGA+PW, PM-KVQ, 해당 상한에서 실행 가능한 HybridQuant·Ruiz를 포함하고, 같은 배치·GPU에서 버퍼와 작업 공간을 포함한 피크 바이트 및 생성 처리량을 확인합니다. 장입력은 별도로 무손실 조건을 확인합니다.

```first_pass
first_pass:
- question: "같은 메모리 상한에서 잠시 낮춘 KV 정밀도의 영향이 KV 복구 뒤에도 하류 GDN 상태에 남아, 다음 바이트를 상태보다 KV에 쓸 때 장문 정답률을 2%p 이상 더 높이는가?"
  source: "하이브리드 frontier 1번·2번. arXiv:2611.38968 §4.2 식 (8)–(9)는 동일한 GDN 계수에서 저장 오차의 감쇠를 모델링한다. arXiv:2612.01267 §3–4는 GDN에서 attention으로 전달되는 정보를 검증했다. 반대 방향의 KV 읽기 → GDN 쓰기 → 후속 로짓 경로가 장문 배분을 바꾸는지는 열려 있다."
  rival: "HybridQuant의 고정 계수 전이와 GGA+PW의 상태 쓰기 보호가 충분하다면, 같은 토큰을 입력하고 문제의 KV 읽기를 복구한 뒤에는 하류 GDN을 추가로 복구해도 후속 로짓과 배분 순위가 거의 바뀌지 않는다. 공동 전이식은 KV 읽기가 바꾼 A와 B의 영향이 상태에 남고, 그 상태를 복구해야 로짓과 배분 순위가 돌아오는 경우를 예측한다."
  test: "같은 프리픽스에서 attention 한 층의 KV 읽기만 한 번 낮은 정밀도로 처리한 뒤 원래 KV로 돌린다. 같은 토큰을 공급하며 그 시점의 하류 GDN 쓰기만 참조값으로 복구하는 분기와 그대로 두는 분기를 비교한다. 그 스텝의 새 KV와 convolution cache는 대조값으로 맞춘다. 이후 정답과 경쟁 토큰의 로짓 차이, 자연 종료, 최종 정오를 읽는다. 이 개입이 예측한 배분 역전을 같은 상한의 실제 공동 스케줄에서 검증한다. 복구 효과와 역전이 함께 나오면 KV 읽기에서 상태 쓰기로 이어지는 경로를 모델에 유지한다. 효과가 실용 차이보다 작다고 판정되면 직접 attention 오차와 상태 저장 오차로 설명하는 전이를 유지한다."
- question: "같은 메모리 상한에서 KV와 상태의 비트 교환이 처음 바꾸는 생성 토큰까지 모델링하면, 고정 토큰 전이가 고른 배분을 뒤집어 장문 정답률을 2%p 이상 개선하는가?"
  source: "하이브리드 frontier 1번. arXiv:2611.38968 §6.7·§8은 고정 토큰 손실을 1,024단계까지 확인했고, 자유 생성은 한 모델 크기의 GSM8K 설정에 한정했다. arXiv:2612.02425 §3.5·§4.1은 토큰 개입 후 정답률을 회복하는 경우와 약 8%p 낮아지는 경우를 관찰했다."
  rival: "고정 토큰에서 추정한 오차 전이가 배분에 충분하다면, 처음 달라진 토큰을 교환해도 최종 정답의 우열은 주로 캐시 설정을 따라간다. 토큰을 다음 입력으로 되먹이는 모델은 일부 갈림에서 캐시는 그대로 둔 채 토큰 하나만 바꿔도 어느 공동 스케줄이 유리한지가 바뀐다고 예측한다. 토큰 불일치 횟수 자체에는 이 예측이 없다."
  test: "같은 상한의 두 공동 스케줄을 새 문항에서 같은 난수로 실행한다. 첫 토큰 불일치 직전에서 각 스케줄의 캐시를 유지하고, 각자 뽑은 토큰과 상대가 뽑은 토큰을 각각 한 번 입력한 뒤 원래 샘플러로 끝까지 생성한다. 갈림 없는 문항도 전체 판정에 포함한다. 갈림 직전 후보 토큰의 로짓·샘플링 확률과, 교환 뒤 정답·자연 종료·16K 도달을 본다. 정답 차이가 토큰 교환을 따라가고 실제 스케줄 우열도 달라지면 토큰 전이를 포함한다. 차이가 캐시 설정을 따라가면 고정 토큰에서 추정한 내부 전이를 우선한다."
- question: "같은 메모리 상한에서 KV 정밀도가 하류 GDN의 양자화 스케일을 바꾸는 효과 때문에, 길어진 출력에서 다음 바이트를 KV에 쓸지 상태에 쓸지가 뒤집히고 정답률이 2%p 이상 달라지는가?"
  source: "하이브리드 frontier 1번·3번. arXiv:2610.15139의 참조 스케일 개입은 상태 노름 폭주를 없앴지만 5.4 nats 손실 중 1.8 nats만 회복했다. arXiv:2612.01267 §5.4의 Ruiz 공동 코덱은 짧은 고정 입력에서 두 캐시의 값 범위를 보정했다."
  rival: "상태의 해상도와 쓰기 주기가 성능을 정한다면, 상태 비트와 쓰기 주기를 고정한 채 스케일의 출처를 바꿔도 같은 상한의 배분 순위는 유지된다. 경쟁 모델은 epsilon^S_t = Q_{b,a_t}(U_t) − U_t, a_t = scale(U_t)에서 KV 읽기가 바꾼 U_t가 반올림 격자까지 움직여 그 순위를 뒤집는다고 본다."
  test: "같은 토큰 이력과 상태 비트·쓰기 주기에서 KV 배분만 다른 진단 분기를 실행한다. 먼저 Ruiz 또는 논문의 지속 스케일을 적용한 대조를 둔다. 이어 KV 읽기의 영향을 받는 하류 GDN 쓰기에서 양자화 전 값은 그대로 두고 스케일만 고정밀 KV 참조 실행에서 가져온다. 같은 그룹의 저장 코드 변화, 후속 정답 토큰 로짓과 최종 정오를 추적한다. 단순 대조로 배분 역전이 사라지면 그 대조를 채택한다. 대조 뒤에도 역전이 남고 스케일 교환을 따라 바뀌면 스케일을 공동 전이의 변수로 둔다. 노름만 회복되고 로짓·정답·배분 우열이 유지되면 이 경로를 배분 모델에서 제외한다."
```

```searches
searches:
- {query: "HybridGDN-FLA bilateral Ruiz joint state KV; hybrid KV recurrent-state write contamination after 2026-12-09", where: "웹 검색 → arXiv 원문", hits: ["arXiv:2612.01267 How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?", "arXiv:2612.18060 Downshift: Workload-Adaptive LLM Serving with Dynamic KV Precision", "arXiv:2612.17776 Premix: Towards Optimal Caching for Hybrid LLM Serving"], open: "활성 KV 읽기 오차가 하류 상태 쓰기에 남아 장문 배분을 뒤집는지는 미측정."}
- {query: "autoregressive reasoning token perturbation trajectory recovery quantization first divergence; after 2026-12-09", where: "웹 검색 → arXiv 원문", hits: ["arXiv:2612.02425 Characterizing Latent Reasoning Dynamics in LLMs"], open: "실제 공동 양자화가 바꾼 토큰과 그 토큰의 후속 정답 효과를 교차 개입으로 검증하지 않았다."}
- {query: "recurrent attention quantization dynamic scale outlier joint after:2026-12-10 before:2026-12-16", where: "arXiv 도메인 검색", hits: [], open: "하류 상태의 스케일을 바꿔 여러 상한에서 공동 배분 순위를 비교한 신규 원문을 확인하지 못했다."}
refs:
- {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968v1", checked: "2026-12-15"}
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/abs/2610.39931", checked: "2026-12-15"}
- {id: "arXiv:2610.29545", title: "PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States", url: "https://arxiv.org/abs/2610.29545", checked: "2026-12-15"}
- {id: "arXiv:2610.15139", title: "When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", url: "https://arxiv.org/abs/2610.15139", checked: "2026-12-15"}
- {id: "arXiv:2612.01267", title: "How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?", url: "https://arxiv.org/html/2612.01267v2", checked: "2026-12-15"}
- {id: "arXiv:2612.02425", title: "Characterizing Latent Reasoning Dynamics in LLMs", url: "https://arxiv.org/html/2612.02425v1", checked: "2026-12-15"}
- {id: "arXiv:2612.18060", title: "Downshift: Workload-Adaptive LLM Serving with Dynamic KV Precision", url: "https://arxiv.org/html/2612.18060v1", checked: "2026-12-15"}
- {id: "arXiv:2612.17776", title: "Premix: Towards Optimal Caching for Hybrid LLM Serving", url: "https://arxiv.org/html/2612.17776v1", checked: "2026-12-15"}
papers:
- {id: "arXiv:2612.01267", title: "How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?", date: "2026-12", result: "Qwen3.5-4B의 2K 공동 페이로드는 112.0 MiB에서 22.6 MiB로 줄었다. 2-bit Ruiz KV의 고정 입력 top-1 일치는 92.48%, 같은 Ruiz 상태와 KIVI KV는 22.4 MiB에서 90.55%였다.", assumption: "잔차 스트림의 공통 평균과 행·열 크기 편차를 보정한다.", endpoint: "§5.4의 고정 입력 토큰 일치율과 2K 페이로드. Appendix D.3의 소규모 생성은 상태 코덱만 사용하고 thinking을 끈다.", open: "W4 장문 공동 생성에서의 정답률과 전환 시 피크 메모리.", contradicts: ""}
- {id: "arXiv:2612.02425", title: "Characterizing Latent Reasoning Dynamics in LLMs", date: "2026-12", result: "64토큰 개입 후 여러 대체 샘플러는 대조군의 정답률을 회복했다. 다른 문제의 추론이나 무작위 토큰 개입은 약 8%p 손실을 남겼다.", assumption: "KV 프리픽스를 압축한 잠재 표현으로 후속 추론 경로를 근사한다.", endpoint: "개입 뒤 잠재 경로와 최종 정답률.", open: "저비트 KV와 활성 GDN 상태가 유발한 한 토큰의 갈림이 공동 배분의 우열을 바꾸는가.", contradicts: ""}
- {id: "arXiv:2612.18060", title: "Downshift: Workload-Adaptive LLM Serving with Dynamic KV Precision", date: "2026-12", result: "실행 중 KV 비트를 낮춰 정적 FP8과 BF16 대비 지연 SLO 위반율을 각각 54%, 89% 줄였다.", assumption: "중첩 INT8 형식에서 하위 비트를 버려 실행 중에 KV 블록을 반환한다.", endpoint: "5개 모델·3개 워크로드의 요청 지연과 SLO.", open: "활성 GDN 상태와 KV를 함께 바꿔 동일 요청 상한에서 얻는 장문 정답률.", contradicts: ""}
- {id: "arXiv:2612.17776", title: "Premix: Towards Optimal Caching for Hybrid LLM Serving", date: "2026-12", result: "3개 하이브리드 모델의 에이전트 워크로드에서 처리량 2.8–7.1배와 평균 첫 토큰 지연 1.9–2.0배 개선을 보고했다.", assumption: "프리픽스 재사용은 해당 경계에 필요한 모든 층의 캐시가 함께 있을 때 가능하다.", endpoint: "프리픽스 캐시 재사용, 처리량, 첫 토큰 지연.", open: "활성 디코드의 공동 양자화 오차와 요청별 비트 배분.", contradicts: ""}
```