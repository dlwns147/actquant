```gaps
gaps:
- title: "KV가 늘어날 때 GDN 상태의 정밀도를 독립적인 value 방향별로 내려도 되는가"
  root_question: >-
    W4 하이브리드 모델에서 KV3를 유지하면서 실행 상태의 독립적인 value 방향을
    메모리가 필요한 순서대로 저정밀도로 전환하면, 같은 피크 메모리와 지연에서
    최선의 기존 배정보다 긴 추론의 정답률을 6%p 이상 높일 수 있는가?
  contribution: >-
    성공하면 하이브리드 서빙 엔진은 요청마다 처음부터 저비트 실행 상태를 예약하거나
    전체 상태를 한꺼번에 압축하는 대신, KV 페이지가 늘어날 때까지 유지할 수 있는
    고정밀 상태의 범위를 전이식에 따라 결정할 수 있다.
  source_type: "bridge"
  source: >-
    Hybrid frontier #2 GGA+PW(arXiv:2610.39931 §4.3, Tables 7–8)는
    5.784 bits/value에서 Qwen3.5-4B 장문 추론 69.83%를 기록했다.
    이 근거를 빼면 동비용에서 이겨야 할 실행 상태 기준이 사라진다.
    Frontier #4 Plane(arXiv:2612.02307 §3, 식 1–3)은 고정 value 투영이
    GDN 전이와 교환됨을 보였다. 이 근거를 빼면 부분 전환의 수학적 근거가 사라진다.
    StateTier(arXiv:2612.07603 §2)는 반복 반올림이 실행 상태를 손상시킨다는 이유로
    실행 중 FP32를 유지한다. 이를 빼면 전체 실행 상태를 보호하는 경쟁 정책이 빠진다.
    E-0108(stage2/observations.md:2–3)은 60–150 MB에서 MATH의 최선 정적 셀이
    K3S5이고, 8–16K에서 K3S5의 정답률이 .66, KV4+FP32가 .85임을 보였다.
    이를 빼면 비교할 예산과 손상 구간의 근거가 사라진다.
    E-0078(:85)은 4B hard MATH 120문항에서 8K 시점 KV4→KV2가
    같은 16K KV 피크의 정적 KV2보다 +10.8%p [3.3,18.3]였다.
    이를 빼면 초반 여유 메모리를 KV에 쓰는 직접적인 경쟁 정책을 놓친다.
  first_pass: >-
    1단계의 투영 잔차 보존 제안을 수정했다. E-0108에서 KV4와 KV3의 차이는
    +1.3%p [-2.2,+4.8]이고 RULER 차이도 1.1%p 이내다.
    잔차를 줄여 KV3를 KV4로 올린다는 원래 설계는 그 교환으로 얻을 이익의 근거가 약하다.
    E-0064(:75)의 동비용 EF 열세와 E-0082(:90)의 실제 GGA 폭에서 KV 매개 오차가
    거의 없다는 결과도 반영했다. 수정안은 KV3의 증가분에 대응해 실행 상태의
    고정밀 부분을 점진적으로 줄인다. 기존 KV의 재생성과 저비트 상태의 복원은 필요하지 않다.
  thesis: >-
    G-31(b), D-089. 장문 생성에서 고정 크기의 실행 상태와 증가하는 KV 사이에
    한 번만 사용할 수 있는 고정밀 상태의 보존 시간을 어떻게 배분할 것인가.
  hypothesis: >-
    GDN의 한 head에서 S'=A_t S+β_t k_t v_tᵀ,
    A_t=α_t(I−β_t k_t k_tᵀ)이다. 직교 value 기저 U에 대해
    S'U=A_t(SU)+β_t k_t(v_tᵀU)가 성립한다.
    따라서 동일한 recurrent 입력에서는 한 value 방향을 낮은 정밀도로 전환해도
    그 방향의 반올림 오차가 다른 방향의 다음 상태 갱신에 직접 섞이지 않는다.
    자유 생성에서는 다음 층과 다음 토큰을 통한 간접 영향이 남는다.
    Plane의 readout 2차 모멘트에서 얻은 중첩 기저를 고정하고,
    높은 고유값의 방향을 FP32로 오래 유지한다. KV 그룹을 추가할 때마다 실제 남은
    바이트에 들어가는 최대 수의 고정밀 방향을 유지하고 나머지를 FP8+SR로 전환한다.
    한 번 전환한 방향은 다시 올리지 않는다. 예측은 126 MiB/요청의 공통 가변 메모리
    예산에서 최선의 기존 정책 대비 전체 적격 MATH 정답률 +6%p 이상이다.
    6%p는 제안한 실용 최소치이며 E-0108의 서로 다른 셀 간 19%p 차이를
    새 방법의 기대 효과로 대입하지 않았다.
  rival: >-
    가장 강한 경쟁 설명은 실행 상태의 정밀도를 보호하는 효과가 고정밀 방향의
    선택과 무관하고, 반복 반올림 횟수와 사용 가능한 KV 정밀도로 결정된다는 것이다.
    ReplaySSM(arXiv:2610.13778 §7.4, Appendix E.4.6)의 공용 FP8+SR
    체크포인트는 네 모델의 측정에서 FP32 정확도의 잡음 범위에 들었다.
    이 결과를 빼면 더 저렴한 정적 상태 대조군이 누락된다.
    이 설명이면 같은 예산에서 정적 FP8+SR 또는 FP32를 최대한 오래 쓰고
    한 번만 압축하는 정책이 새 방법과 6%p 이내로 동등하거나 더 좋다.
    반례를 먼저 구성했다. n=600에서 제안법 450개, 정적 K3S5 402개,
    단일 전환 448개, FP8+SR 452개 정답이고 피크와 지연이 같다면,
    K3S5만 상대하는 원래 WIN은 +8%p로 통과하지만 가장 강한 대조군에는
    −0.33%p다. 수정한 WIN은 기존 정책 전체를 상대로 하므로 정확도 절에서 실패한다.
    수정 후에도 제안법이 모든 대조군보다 7%p 높고 비용 조건을 통과하지만
    무작위 기저도 똑같이 이길 수 있다. 이 결과는 배정 방법의 승리이며
    readout 고유방향의 인과적 우월성은 주장하지 않는다.
  estimand: >-
    사전에 고정한 적격 MATH 문항에서 제안법의 finalize87 정답률과
    같은 자원 제약을 충족한 최선의 기존 정책 정답률의 차이.
    각 문항에서 동일한 seed를 사용하고, 모든 대조군과의 paired 차이 중
    최솟값을 추정한다. 16,384토큰 cap 도달은 오답이다.
  poc: >-
    Qwen3.5-4B AWQ awqclipstd W4, thinking template, 권장 sampling,
    KIVI g128+Hadamard, B=16, 동일 H200 또는 A100.
    먼저 판정 외 calibration 문항으로 published GGA+PW와 정적 FP8+SR,
    ReplaySSM의 공용 FP8+SR을 재현하고 실제 저장량과 지연을 확인한다.
    합법적인 각 정책에 동일한 calibration 허용량을 준다.
    가장 싼 선행 검사는 32개 개발 문항에서 FP32 유지,
    FP32→전체 FP8+SR 단일 전환, 중첩 방향별 전환을 구현하여
    동일 입력에서 보호 방향의 상태가 산술 오차 범위 안에서 일치하는지,
    전환 때 임시 복사본 없이 메모리 한도를 지키는지 확인하는 것이다.
    FP8+SR만으로 손상이 사라지거나 부분 전환이 지연 한도를 넘으면
    기존 정책을 채택하고 이 설계를 종료한다.
    판정은 사전 사용 이력이 없는 MATH test 600문항을 목표로 한다.
    적격 조건은 렌더링한 prompt가 512토큰 이내이고 calibration과 중복되지 않는 것이다.
    600개 확보 여부는 제공된 source에서 확인할 수 없다.
    가장 싼 확인은 기존 사용 문항 ID와 prompt 길이만 대조하는 것이다.
    부족하면 실제 n으로 검출력을 다시 계산하고 판정 가능 여부를 결정한다.
    생성 결과나 자기 출력 길이로 적격 문항을 고르지 않는다.
    대조군은 K3S5, 가능한 최선의 정적 KV×state, K3+FP8/SR,
    K3에서 FP32→전체 저비트 단일 전환, PM-KVQ 또는 E-0078식 progressive KV와
    FP32 state, 예산에 맞는 ReplaySSM·LeapQuant·Plane이다.
    각 방법의 공개 recipe를 우선하며 이식 차이와 calibration 비용을 기록한다.
    출판 방법의 재현 오차가 해결되지 않으면 그 비교는 보류한다.
    판정 문항으로 후보를 선택하지 않는다.
    RULER-hard는 16K·32K 각각 네 과제×50개를 별도 공통 예산에서 실행한다.
    PoC의 일차 판정은 MATH이고 긴 입력의 비열등성은 후속 확인이 필요하다.
    초기 32문항×3개 방법은 3,500 tok/s 가정에서 최대 생성 약 0.125 GPU-h다.
    600문항×8개 방법의 생성 상한은 같은 가정에서 6.24 GPU-h다.
    독립 GPU 8개라면 생성 부분은 약 47분이다. 이는 기존 엔진의 처리량을
    빌린 계획치이며 새 kernel의 처리량, prefill, calibration, 컴파일은 미측정이다.
    4시간 cycle에는 우선 선행 검사를 넣고, 실측 처리량으로 전체 비용을 확정한다.
  win_kill: >-
    WIN은 제안법이 모든 적격 대조군보다 MATH에서 관측상 6%p 이상 높고
    각 paired 차이의 단측 95% 하한이 0을 넘으며, 동일한 실제 메모리 한도와
    추가 연산·지연 허용량을 지키는 경우다. 모든 대조군을 이겨야 하는
    intersection-union 판정을 사용한다. 결과가 성립하면 부분 전환을 채택한다.
    어느 한 기존 정책이 제안법보다 유의하게 우세하면 그 정책을 채택한다.
    가장 강한 대조군 대비 양측 90% 구간이 ±6%p 안에 들어오면 실용적 동률로
    처리하고 구현과 실행 비용이 낮은 기존 정책을 채택한다.
    적격 대조군 하나에 대해 제안법의 단측 95% 상한이 +6%p보다 작으면
    이 예산·모델·출력 한도에서 부분 전환으로 의미 있는 우위를 얻는 방향을 종료한다.
    나머지는 불확정이다. 비용을 초과하거나 비교 구현이 잘못됐을 때는
    방법의 정확도에 관한 결론을 내리지 않는다.
    1단계에서 제안한 RULER 1%p 비열등성은 길이당 200문항으로 보장하기 어려우므로
    이 PoC의 WIN에서 제외한다. 최종 charter 승격은 긴 입력 검증 후에 결정한다.
  arithmetic: >-
    공식 Qwen3.5-4B config 기준 recurrent 값은
    24×32×128×128=12,582,912개다. FP32는 48 MiB,
    GGA+PW 5.784 b/value는 약 8.676 MiB,
    FP8은 scale 제외 12 MiB다.
    attention KV 값은 토큰당 8×2×4×256=16,384개다.
    g128마다 scale과 zero가 각각 2 bytes라는 계획 가정에서
    K2/K3/K4는 토큰당 4,608/6,656/8,704 bytes다.
    prompt 512+출력 16,384의 16,896토큰에서 각각 74.25/107.25/140.25 MiB다.
    최근 BF16 127토큰의 K3 대비 추가량은 최대 3.163 MiB,
    K2 대비 약 3.411 MiB다.
    따라서 126 MiB 가변 예산에서 K3S5의 보수적 상한은 약 119.09 MiB,
    K3+FP8은 scale 포함 약 122.60 MiB,
    K2+FP32는 약 125.66 MiB다.
    K3+FP32는 약 158.41 MiB로 전체 길이를 수용하지 못한다.
    이 산술은 공통 convolution state·workspace 등을 뺀 가변부 모델이며
    실제 packed 피크는 이들을 모두 포함해 동일하게 맞춘다.
    Plane 방식으로 recurrent 세 층마다 기저를 공유할 때 FP32 기저는
    8×32×128×128×4=16 MiB/GPU, B16에서 요청당 1 MiB다.
    FP8 방향마다 128개 key 계수에 2-byte scale 하나를 붙이면 전체 저정밀
    상태는 12.1875 MiB다. 모든 head에서 FP32 value 방향을 하나 더 유지하는
    비용은 약 0.280 MiB/요청이다.
    따라서 16,896토큰에서 약 8개 방향을 FP32로 남길 수 있고,
    12,288토큰에서는 약 119개를 유지할 수 있다.
    단일 전환 대조군은 최대 약 11.8K개 전체 토큰까지 FP32를 유지한 후
    전부 FP8로 내린다. 같은 한도 안에서 두 정책이 실제로 다른 결정을 내린다.
    dense U를 그대로 쓰면 v와 readout의 두 행렬-벡터 곱에 토큰당
    약 4×24×32×128²=50.3 MFLOPs가 추가된다.
    초기화·기저 추정·변환·SR·repacking·선택 비용을 해당 방법에 부과한다.
    동일 GPU에서 prefill, TPOT, end-to-end latency와 처리량을 측정하며
    추가 연산의 지연 비용을 숨기지 않는다.
    paired discordance q=.20을 계획 가정으로 두면 n=600에서
    차이의 95% 반폭은 약 3.6%p, q=.30이면 4.4%p다.
    단측 α=.05, 80% power로 +6%p와 0을 구분하는 근사 필요량은
    각각 344개와 516개다. 여러 대조군 동시 승리의 검출력은 더 낮을 수 있다.
    첫 개발 결과로 q를 추정해 판정 가능성을 다시 확인한다.
    RULER 길이당 n=200, q=.05라면 95% 반폭은 약 3.1%p다.
    이 표본으로 1%p 비열등성을 일반적으로 판정할 수 없다.
leads:
- >-
    1단계의 잔차 투영을 이용해 KV3→KV4를 지원하는 방향은 보류한다.
    E-0108의 KV3·KV4 차이가 작고 E-0064에서 동비용 EF가 RTN보다 열세였다.
    CarryKernel의 INT8 잔차 결과는 더 싼 보정 대조군을 추가하지만
    동일한 W4 장문 MATH에서의 비용 대비 회복량은 확인되지 않았다.
- >-
    E-0070에서 단일 layer-0 상태 오류의 장기 효과가 attention KV에 남았지만
    E-0082에서 실제 GGA 폭의 효과는 거의 0이었다.
    이 결과를 근거로 실행 중 KV 재생성이나 상태 복원 정책을 제안할 수는 없다.
- >-
    E-0108의 단일 요청 메모리별 우승자가 continuous batching에서도 유지되는지는 열려 있다.
    StateTier가 이미 KV·실행 상태·체크포인트의 공유 풀을 구현했으므로,
    단순한 공동 풀 도입이나 preemption 횟수 재측정은 독립적인 기여로 남기지 않았다.
```

```searches
searches:
- query: '"Qwen3.5" GDN "FP8" stochastic rounding state long reasoning LeapQuant 4B checkpoint quantization Qwen3.5-4B 2026 arxiv'
  where: "웹 검색, arXiv 및 공개 구현"
  hits:
  - "arXiv:2610.13778 ReplaySSM: Cache SSM Inputs, Not State"
  - "arXiv:2610.39931 Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows"
  - "github:leapquant/LeapQuant"
  open: "공용 FP8+SR이 가장 저렴한 유력 대조군이다. W4·KIVI g128·16K cap에서 동일 피크의 결과가 필요하다."
- query: '"Qwen3.5" dynamic precision mid-generation switching recurrent state early high precision resource pressure 2026 arxiv KV budget progressively compress split precision hybrid state downgrade'
  where: "웹 검색, arXiv 원문"
  hits:
  - "arXiv:2612.07603 Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving"
  - "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"
  open: "실행 중 FP32를 유지하는 정책과 KV 증가에 따라 실행 상태를 부분 압축하는 정책의 동비용 비교."
- query: '"Qwen3.5" "Gated DeltaNet" error feedback low rank residual projection recurrent state quantized decoding CarryKernel low bits compressed residual 2026'
  where: "웹 검색, GitHub"
  hits:
  - "github:tomalmog/carrykernel CarryKernel"
  - "arXiv:2612.02307 Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual"
  open: "저비트 잔차를 사용하는 공개 구현은 존재한다. 긴 생성에서 KV와 실행 상태의 공동 피크를 맞춘 비교는 확인되지 않았다."
- query: '"Gated DeltaNet" mixed precision "value" orthogonal rotation projected dimensions state quantization split high precision value columns per token Qwen3.5 arxiv'
  where: "웹 검색, arXiv"
  hits:
  - "arXiv:2612.02307 Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual"
  open: "Plane은 고정 기저와 적응 잔차를 사용한다. KV가 증가할 때 전체 value 차원을 유지하면서 일부 방향의 저장 정밀도만 내리는 비교는 확인되지 않았다."
- query: "site:arxiv.org Gated DeltaNet running state FP8 stochastic rounding 4B long generation limits scaling after:2026-12-09"
  where: "웹 검색, arXiv"
  hits: []
  open: "frontier 갱신일 이후 이 정책 비교를 직접 해결한 추가 논문을 찾지 못했다."
refs:
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", url: "https://arxiv.org/html/2612.07603v1", checked: "2026-12-13"}
- {id: "github:tomalmog/carrykernel", title: "CarryKernel", url: "https://github.com/tomalmog/carrykernel", checked: "2026-12-13"}
- {id: "github:leapquant/LeapQuant", title: "LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization", url: "https://github.com/leapquant/LeapQuant", checked: "2026-12-13"}
- {id: "hf:Qwen/Qwen3.5-4B-config", title: "Qwen3.5-4B config.json", url: "https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/config.json", checked: "2026-12-13"}
papers:
- id: "github:tomalmog/carrykernel"
  title: "CarryKernel"
  date: "2026-11"
  result: >-
    공개 저장소의 자체 보고에서 uniform INT8 GSM8K 41%가
    error feedback과 per-V scaling을 사용하면 BF16과 같은 81%로 회복됐다.
    INT8 state와 INT8 residual을 합한 실질 절감은 FP32 대비 약 2배다.
  assumption: "반복 write-back에서 잔차를 유지하면 작은 갱신의 손실을 줄일 수 있다."
  endpoint: "저장소의 GSM8K 및 fused kernel 결과. 독립 재현은 미확인."
  open: "W4 하이브리드의 긴 자연 생성과 공동 KV 예산에서 FP8+SR 및 GGA+PW 대비 우위."
  contradicts: "E-0064와 조건부 긴장 관계. 모델, 폭, scale 및 평가 설정이 달라 직접 모순은 확정할 수 없다."
```

**검증 한계**

- E-0108은 fake quantization 결과다. 예산별 재채점과 실제 packed 엔진의 동적 전환 결과는 구분해야 한다.
- 126 MiB 예산, 6%p 최소 효과, 적격 600문항, discordance 가정은 이번 설계에서 정했다. 적격 문항 수와 실제 커널 비용은 확인되지 않았다.
- 부분공간 전이의 수학적 근거와 모델 차원은 공개 자료에서 확인했다. 자유 생성 정확도의 회복량과 추가 행렬 연산의 지연은 아직 검증되지 않았다. [Plane §3](https://arxiv.org/html/2612.02307v1) · [Qwen3.5-4B 설정](https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/config.json)
- 가장 먼저 이 가설을 무너뜨릴 수 있는 결과는 정적 FP8+SR의 충분한 회복이다. 공개 연구에서 이미 강한 결과가 있으므로 선행 비교에 포함했다. [ReplaySSM §7.4](https://arxiv.org/html/2610.13778v1) · [StateTier §2](https://arxiv.org/html/2612.07603v1)