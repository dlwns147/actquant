```first_pass
first_pass:
- question: >-
    고정 W4 Qwen3.5-4B에서 Gated DeltaNet 상태의 전체 반올림 잔차 대신 일부 value 방향만 전이식에 맞춰 보존하고
    나머지 메모리를 KV에 배정하면, 같은 실측 피크 메모리와 지연에서 최선의 기존 배정보다
    16K 한도 MATH 정답률을 3%p 이상 높이면서 16K·32K RULER-hard 점수를 유지할 수 있는가?
  source: >-
    Hybrid frontier #1, arXiv:2611.38968 Algorithm 1 및 §§4.3, 6.3, 8. KV4+state6+error feedback의
    512토큰 캐시는 13.6 MB로 보고됐지만, 요청 내내 살아 있는 16비트 잔차를 더하면 약 38.8 MB다.
    이 값은 표에서 재계산한 값이며 GPU 피크 실측치는 아니다. 같은 셀의 GSM8K 정답률은 55.5%,
    BF16은 60.0%였다. Frontier #4의 Plane(arXiv:2612.02307 §3)은 고정 value 투영이 상태 전이와
    교환됨을 보였으나 4B의 주 비교는 4K 입력의 짧은 답변이다. areas.md의 E-0108 요약에서는
    예산과 출력 길이에 따라 K2S5, K3S5, FP32-state 사이에서 최선 셀이 바뀐다.
  rival: >-
    Frontier #1은 전체 잔차를 다음 상태 갱신 뒤에 더한다. Frontier #2의 GGA+PW는
    문항과 무관하게 최근 write를 보존하며, Plane은 저랭크 상태 자체를 유지한다.
    ReplaySSM §6은 저정밀도 read와 고정밀도 recurrence를 분리하는 더 강한 대조군이다.
    새 가설은 저비트 전체 상태에 작은 잔차 투영만 더해도, 동일한 recurrent 입력에서 보존 방향의
    write-back 오차를 매 스텝 제거할 수 있다는 것이다. LRB+BDR은 작은 write의 크기와 방향을
    보존하므로, 투영 방향보다 write 누락이 중요하다면 같은 바이트에서 이 가설의 이점이 사라진다.
  test: >-
    상태를 Q로 저장하고 직교 value 기저 U에 대한 반올림 잔차 R=(S-Q)U를 별도로 저장한다.
    다음 상태 전이에 Q+RUᵀ를 입력한다. 전이의 선형부는 왼쪽에서 곱해지므로 동일한 입력과
    정확한 산술에서 유지된 U 방향은 비양자화 recurrence와 일치한다. 실제 정밀도와 자유 생성은
    별도로 검증한다. 판정 문항을 제외한 캘리브레이션에서 기저와 정책을 고정한다. KV 그룹을
    봉인할 때만 잔차의 중첩 rank를 줄여 공간을 확보하고, 그 공간으로 아직 봉인하지 않은
    KIVI g128 그룹을 더 높은 정밀도로 저장한다. 이미 버린 잔차와 KV 비트는 복원하지 않는다.
    먼저 E-0108의 교차 예산 하나에서 기존 셀을 같은 실측 피크로 재현하고, 저비트 상태만 잃은
    MATH 정답과 낮은 KV 정밀도에서 잃은 검색 정답이 각각 남는지 확인한다. 둘 중 하나가
    사라지면 해당 예산에서 배분 교환의 근거가 약해진다. 작은 동일-prefix 진단에서는
    전이 전 투영 보정, 전이 후 투영 보정, 같은 rank의 무작위 기저를 비교한다.
    최종 판정은 새 Suite v1 문항에서 자연 생성한 MATH의 paired 정답률과 16K·32K
    RULER-hard다. 16,384토큰 도달은 오답으로 센다. 최선의 static KIVI g128×state 셀,
    GGA+PW, PM-KVQ, 전체 및 저비트 잔차 error feedback, 그리고 예산에 들어오는
    Plane·ReplaySSM·LRB+BDR을 동일한 캘리브레이션 허용량으로 비교한다. 같은 GPU·배치·입력 길이·
    출력 한도에서 기저, 잔차, KV 메타데이터, 재패킹과 workspace를 포함한 피크 바이트,
    추가 연산과 prefill·decode 지연을 측정한다. MATH가 최선 대조군보다 3%p 이상 높고
    paired 95% 신뢰구간 하한이 0을 넘으며, 각 RULER 길이에서 1%p 비열등성을 충족하고
    지연이 늘지 않으면 새 배정을 선택한다. 그 외에는 최선 대조군을 유지한다.
    3%p 개선과 1%p 비열등성은 이 제안의 판정 기준이다.
```

```searches
searches:
- query: "after:2026-12-09 hybrid LLM recurrent state KV cache replay recovery exact rollback inverse delta rule inference arxiv December 2026"
  where: "웹 검색, arXiv 원문 확인"
  hits: ["arXiv:2610.13778 ReplaySSM: Cache SSM Inputs, Not State", "arXiv:2612.14411 StateCake: Compiling Versioned Recurrent State for Branched LLM Inference"]
  open: "ReplaySSM은 분리된 체크포인트를, StateCake는 분기 상태 공유를 검증했다. 단일 생성에서 잔차 메모리를 KV 정밀도로 이전한 비교는 확인되지 않았다."
- query: "after:2026-12-09 arxiv hybrid LLM recurrent state quantization Gated DeltaNet persistence modes transition product slow subspace precision Qwen covariance projected recurrent state compression"
  where: "웹 검색, arXiv 원문 확인"
  hits: ["arXiv:2612.02307 Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", "arXiv:2608.27513 DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization"]
  open: "Plane은 value 부분공간의 닫힌 전이를 보였다. DAMP의 GDN 감쇠 순위는 head 단위다. 긴 자연 생성에서 어느 정도의 잔차 투영이 충분한지는 남아 있다."
- query: "after:2026-12-09 before:2026-12-14 arxiv \"recurrent state\" \"quantization\" hybrid Qwen state decay key subspace compression dynamic decoding"
  where: "웹 검색, arXiv 원문 확인"
  hits: ["arXiv:2612.12939 Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention"]
  open: "12월 8일 제출 논문에서 GGA의 짧은 캘리브레이션 편향을 확인했다. 12월 9일 frontier 갱신 이후 이 공동 배분 비교를 직접 해결한 연구는 확인되지 않았다."
- query: "arxiv error feedback compressed residual low rank state recurrent Gated DeltaNet \"Preserving Updates\" small updates key subspace bypass"
  where: "웹 검색, arXiv 원문 확인"
  hits: ["arXiv:2610.15709 Preserving Updates in Low-Bit Recurrent State Quantization"]
  open: "작은 write를 보존하는 저랭크 대조군이다. 전이를 거친 잔차 투영이나 같은 총 피크에서의 KV 재배정은 평가하지 않았다."
refs:
- {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968v1", checked: "2026-12-13"}
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931v1", checked: "2026-12-13"}
- {id: "arXiv:2612.02307", title: "Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", url: "https://arxiv.org/html/2612.02307v1", checked: "2026-12-13"}
- {id: "arXiv:2610.13778", title: "ReplaySSM: Cache SSM Inputs, Not State", url: "https://arxiv.org/html/2610.13778v1", checked: "2026-12-13"}
- {id: "arXiv:2608.27513", title: "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization", url: "https://arxiv.org/html/2608.27513v1", checked: "2026-12-13"}
- {id: "arXiv:2612.12939", title: "Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention", url: "https://arxiv.org/html/2612.12939", checked: "2026-12-13"}
- {id: "arXiv:2610.15709", title: "Preserving Updates in Low-Bit Recurrent State Quantization", url: "https://arxiv.org/html/2610.15709", checked: "2026-12-13"}
- {id: "arXiv:2612.14411", title: "StateCake: Compiling Versioned Recurrent State for Branched LLM Inference", url: "https://arxiv.org/html/2612.14411v1", checked: "2026-12-13"}
papers:
- {id: "arXiv:2610.13778", title: "ReplaySSM: Cache SSM Inputs, Not State", date: "2026-10", result: "네 모델 평균 GPQA-Diamond 손실이 공용 NVFP4+SR 체크포인트에서 13.05%p, NVFP4 read와 FP8+SR recurrence를 분리했을 때 1.77%p였다.", assumption: "낮은 read 정밀도의 잔차가 recurrence 체크포인트에 직접 재입력되는 경로를 차단한다.", endpoint: "생성 정답률과 PG-19 teacher-forced KL. Qwen3.5-4B 포함.", open: "체크포인트와 입력 버퍼를 포함한 같은 피크에서 KV 정밀도까지 교환했을 때의 효과.", contradicts: ""}
- {id: "arXiv:2612.12939", title: "Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention", date: "2026-12", result: "GDN 4비트 GGA에서 2K 캘리브레이션의 RULER-2K 점수 41.59가 보정 후 45.78로 상승했다. 32K 캘리브레이션은 45.82였다.", assumption: "짧은 캘리브레이션은 긴 수명의 head를 과소평가한다.", endpoint: "표 5의 동비트 GDN 비교와 별도의 Qwen3.5-2B 검색 실험.", open: "보정된 GGA가 PW 및 공동 KV 배분을 포함한 긴 자연 생성에서도 우세한가.", contradicts: ""}
- {id: "arXiv:2612.14411", title: "StateCake: Compiling Versioned Recurrent State for Branched LLM Inference", date: "2026-12", result: "GDN beam search의 피크 상태 메모리가 full copy 및 OneLA 대비 최대 5.8배 감소했다.", assumption: "공통 조상의 checkpoint와 전이 로그를 여러 분기가 공유할 수 있다.", endpoint: "분기 디코딩의 피크 상태 바이트와 실행 시간.", open: "공통 생성 분기가 없는 요청의 실행 상태 정밀도와 KV 간 교환.", contradicts: ""}
```

방법의 직접 근거는 [Joint KV-Cache and Recurrent-State Quantization, Algorithm 1 및 §4.3](https://arxiv.org/html/2611.38968v1)과 [Plane, §3](https://arxiv.org/html/2612.02307v1)이다. 상태 보존 방식의 대조군은 [GGA+PW](https://arxiv.org/html/2610.39931v1), [ReplaySSM](https://arxiv.org/html/2610.13778v1), [LRB+BDR](https://arxiv.org/html/2610.15709)이다.