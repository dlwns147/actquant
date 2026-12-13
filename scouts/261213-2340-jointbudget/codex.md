```gaps
gaps:
- title: "출력 중 순환 상태와 KV 키의 오차가 겹치는 곳에 정밀도 배분"
  root_question: "Qwen3.5-4B에서 시퀀스당 60–200 MB의 고정 상한 아래 생성할 때, 순환 상태와 KV 키가 같은 어텐션 점수 차이에 주는 오차를 함께 계산해 정밀도를 배분하면, 각 상한의 최선 정책보다 평균 정답률을 2%p 이상 높이면서 장문 검색 성능을 유지할 수 있는가?"
  contribution: >-
    공동 오차를 기준으로 상태 헤드와 KV 페이지를 보호하는 온라인 정책이 고정 W4와 동일한 실행 비용에서
    MATH·ZebraLogic의 정확도–메모리 곡선을 개선한다. 이 결과가 나오면 하이브리드 서빙 엔진은
    메모리가 찰 때 KV 압축 시점과 상태 압축 시점을 각각 정하는 대신, 현재 보존 중인 상태와 키가
    같은 읽기에 미치는 영향을 기준으로 다음 정밀도 하향 대상을 정할 수 있다.
  source_type: "bridge (our observation x a paper's account)"
  source: >-
    하이브리드 frontier 1행 arXiv:2611.38968 §7.1·§8은 4B KV4/S6의 교사 강제 NLL 교차 효과
    +0.003 nats를 근거로 거의 분리 가능한 배분과 KV 우선 압축을 제시한다. 이 논문을 빼면 뒤집어야 할
    배분 규칙이 사라진다. arXiv:2611.01909 Fig. 1b의 9B 딕셔너리 검색에서는 순환 블록 출력을
    이식해 같은 KV에서 검색 대상을 97–99% 바꿨다. 이 논문을 빼면 쿼리만 교차하고 K/V 쓰기 이력을
    고정할 근거가 약해진다. observations.md 8–9, 14–16행의 E-0110·E-0111은 늦은 상태 전환이
    일부 상한에서 정적 배분을 이겼지만, 144.83 MB에서 기존 정책을 문제별로 고르는 교차검증 오라클은
    PK 대비 −0.2%p [−1.2, +1.0]였음을 보여 준다. 이 기록을 빼면 기존 정책을 고르는 방안을 제외할
    근거가 사라진다. 109행 E-0082를 빼면 이미 양자화된 상태가 과거 KV에 남긴 오차와 현재 쿼리가
    저비트 키를 읽을 때의 오차를 분리해야 할 이유가 약해진다.
  first_pass: >-
    1단계의 쿼리×키 질문을 유지하고 144.83 MB 단일 비교를 60·80·100·125·150·200 MB 곡선으로
    바꿨다. E-0111 때문에 기존 조합을 문제별로 고르는 방법은 제외했다. E-0082 때문에 이전 상태 오차가
    기록된 KV 행을 복구하는 개입도 제외했다. 새 개입은 같은 K/V 쓰기 이력에서 현재 쿼리와 현재 키
    읽기 정밀도만 교차한다. 최종 판정은 이 개입의 효과와 독립적으로 실제 정답률로 내린다.
  thesis: "D-094 및 G-31 D1. 고정 W4에서 출력 길이에 따라 여러 메모리 상한에 공통으로 적용되는 온라인 KV×활성 상태 배분."
  hypothesis: >-
    현재 쿼리의 상태 오차를 δq, 두 후보 키의 차이를 Δk, 그 양자화 오차를 δΔk라 하면 상대 점수
    오차에는 δq·Δk, q·δΔk, δq·δΔk가 들어간다. 앞의 두 항도 같은 방향이면 합의 제곱에서
    서로 증폭된다. 같은 바이트를 쓰는 두 조치의 우열이 이 결합 오차 때문에 바뀐다고 예측한다.
    별도 보정 자료에서 현재 디코딩 신호로 이 오차를 추정하는 작은 투영을 고정한다. 디코딩 중에는
    현재 상한과 남은 바이트, 최근 쿼리, 현재 코드에서 계산한 하향 변환 잔차로 다음 선택의 손실을
    예측한다. 서로 다른 상태 헤드와 KV 키 페이지에 정밀도를 남기는 새 배치를 만든다. 폐기한 KV 비트나
    버린 상태 잔차는 복구 대상으로 잡지 않는다. 상태를 다시 넓은 형식으로 쓰더라도 그 시점 이후의
    반올림만 줄어든다. 예측할 실용 효과는 여섯 상한과 두 과제에 동일 가중치를 둔 정답률 차이 +2%p 이상이다.
  rival: >-
    Frontier 2행의 GGA+PW와 PM-KVQ/PK가 구현하는 분리 배분이 주 대조다. 같은 새 페이지·헤드 선택지,
    변환 경로, 보정량을 주고 상태 점수와 KV 점수의 합으로 고르는 대조도 둔다. 상한별 기준은 이 대조,
    최선 정적 KIVI g128×상태, LS, PM-KVQ/PK, 그리고 동비용에서 충실히 실행된 ARKV/R-KV와
    FP32 상태 또는 GGA+PW의 조합 가운데 독립 보정 세트에서 가장 강한 정책으로 고정한다. 분리 설명은
    동일 접두사에서 쿼리 출처를 바꿔도 KV 보호의 이득 순위가 대체로 유지된다고 예측한다.
    구체적인 반례는 새 저장 형식 자체가 기존 PK보다 +3%p를 회복하고, 분리 점수와 공동 점수가 모두
    그 이득을 얻는 경우다. 바이트, 연산, 지연, 검색 조건을 모두 통과해도 두 정책의 정답률 차이는
    0%p라서 WIN의 효과 크기와 신뢰구간 조건을 충족하지 못한다. 다른 원인으로 공동 정책이 가장 강한
    대조를 이기면 배분법은 채택할 수 있고, 점수 오차의 인과 설명은 별도로 남는다.
  estimand: >-
    새 문항에서 공동 정책과 사전 고정된 상한별 최강 대조 사이의 짝지은 정답률 차이. 한 문항의 여섯
    상한 점수를 먼저 평균하고, MATH와 ZebraLogic에 같은 가중치를 준다. 같은 문항의 상한별 결과를
    독립 표본으로 세지 않는다.
  poc: >-
    우선 코덱 스모크로 같은 실측 비용의 두 조치가 가능한지 확인한다. 이어 별도 MATH·ZebraLogic
    접두사 96개를 목표로, 예산이 차는 첫 지점에서 같은 생성 이력으로 네 쿼리×키 조합을 재생한다.
    V·키 쓰기 이력·나머지 층은 고정한다. 두 예산 동률 조치에서 결합 점수와 분리 점수의 순위가
    다를 때는 각 조치로 16K까지 자연 생성해 선택이 맞았는지 확인한다. 케이스가 부족하면 기전 검증은
    미결이다. 96쌍에서 불일치율 0.20이면 정답률 차이의 95% 반폭이 약 9%p라서 이 단계는 큰
    순위 반전과 실행 가능성만 판별한다. 두 자연 생성 분기의 출력은 최대 315만 토큰이다. 재생과
    스모크를 포함한 첫 슬라이스는 4시간 내, 최대 4 GPU-hours를 목표로 한다. 최종 비교는 새 MATH
    1,200개와 ZebraLogic 최대 1,000개를 계획하되, 기존 평가와 겹치지 않는 수를 먼저 확인한다.
    MATH는 finalize87, ZebraLogic은 정답 격자 전체 일치로 채점하고 16K 상한 도달은 오답이다.
    RULER-hard는 8·16·32K에서 상한별로 같은 문항을 비교하고, 입력을 전부 보관할 수 없는 상한에는
    동일한 적격 입력 보존 대조를 둔다. 문항 수가 부족하거나 기준 정책을 재현하지 못하면 타당성 결과로 기록한다.
  win_kill: >-
    WIN은 최강 대조 대비 평균 +2%p 이상이고 문항 단위 짝지은 95% 신뢰구간 하한이 0보다 크며,
    검색과 비용 조건을 모두 통과하는 경우다. 상한별·과제별 결과도 공개하고, 어느 상한에서든 2%p
    이상의 손실이 신뢰구간으로 뒷받침되면 채택하지 않는다. 장문 검색은 동일 상한의 대조 대비 관측
    평균을 유지하고, 사전 고정한 2%p 검출 한계의 비열등 조건을 충족해야 한다. 이 경우 공동 배분을
    채택한다. 양측 구간이 ±2%p 안이면 실용 동률로 기존 정책을 유지한다. 상한이 +2%p 미만이거나
    검색 또는 비용의 열세가 확인되면, 이 모델·코덱·상한군에서 이 공동 점수에 추가 비용을 쓰는
    방안을 접는다. 나머지 구간은 미결이다. 첫 스모크에서 공통 예산 내 교환이 불가능하면 실행 가능한
    비교가 성립하지 않는다. 2%p와 검색 검출 한계는 이번 제안의 사전 판정값이다.
  arithmetic: >-
    arXiv:2611.38968 §3.4의 4B 형상에서 상태 헤드 두 개의 FP32→INT8 전환은 원시 코드
    2×128×128×24/8 = 98,304 B를 절약한다. 전체 어텐션 한 층의 K만 128토큰씩 담은 블록
    여섯 개에 1비트씩 남기는 데 6×128×4×256/8 = 98,304 B가 든다. 한 조치는 두 상태 헤드를
    유지하고 여섯 K 블록을 내리며, 다른 조치는 반대로 한다. 이는 코드 페이로드 산술이다. 첫
    스모크에서 실제 슬롯을 재고 필요하면 양쪽 블록 묶음을 다시 맞춘다. 두 정책 모두 매 스텝 KV,
    상태, 스케일·제로점, 인덱스, PW 큐, 프리필·디코딩 작업 공간, 변환 중 동시 상주분을 포함해
    상한을 지켜야 한다. 점수 산출·변환의 FLOPs, 바이트 읽기, p95 토큰 지연 및 전체 요청 시간,
    보정과 후보 선택 GPU-hours를 각각 청구한다. 2,200쌍과 두 정책·여섯 상한에서 최악의 출력량은
    4.33억 토큰이다. 실측 처리율이 3,500 tok/s/GPU라면 생성만 약 34.3 GPU-hours이고, 4 GPU에
    이상적으로 나누면 약 8.6시간이다. 프리필·보정·검색·대조 재현은 별도 계측하며 이 수치에 포함하지
    않았다. 최종 비교의 실측 처리율을 예비 실행에서 얻어 64 GPU-hour 상한을 다시 확인한다.
    과제별 문항 간 분산이 같고 상한 평균의 문항별 짝차 분산이 0.20이면 차이의 95% 반폭은 약
    1.9%p다. 이는 계획 가정이며, E-0113/E-0115의 ~0.6%p SE는 단일 상한·1,086문항×3시드의
    다른 비교이므로 옮겨 쓰지 않는다.
leads:
- "과거 KV에 남은 상태 오차를 복구하는 대안은 보류한다. E-0070은 4B 첫 층의 강제 오차에서 그 경로를 찾았지만, E-0082는 실사용 GGA 폭에서 꼬리가 거의 0이고 이를 가격에 넣어도 배분이 개선되지 않았다고 보고했다. 이 경로를 되살리려면 실사용 코덱의 새 정답 손실에서 복구 가능한 꼬리가 먼저 관측돼야 한다."
```

```searches
searches:
- {query: "after:2026-12-09 hybrid Gated DeltaNet long reasoning state cache cap termination writeback joint budget recurrent memory", where: "웹 검색 및 arXiv 원문", hits: ["arXiv:2612.02307 Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual"], open: "상태 표현의 저장 효율은 비교할 수 있지만, 검색에서 12월 9일 이후 같은 모델의 자연 생성에서 여러 상한을 건너 KV와 활성 상태를 공동 배분한 결과는 확인하지 못했다."}
- {query: "E-0111과 동일한 비용에서 비교할 ARKV, R-KV, StateTier", where: "observations.md 18행의 arXiv ID 원문", hits: ["arXiv:2603.08727 ARKV", "arXiv:2505.24133 R-KV", "arXiv:2612.07603 StateTier"], open: "ARKV와 R-KV는 강한 KV 대조를 제공한다. StateTier는 활성 상태를 FP32로 유지하며 저장된 복사본을 압축한다. 세 논문에서 요청별 상한군에 걸쳐 활성 상태와 KV의 정밀도를 공동 변경한 결과는 확인되지 않았다."}
- {query: "ZebraLogic benchmark arXiv and released puzzle count", where: "arXiv 및 공식 데이터셋 카드", hits: ["arXiv:2502.01100 ZebraLogic: On the Scaling Limits of LLMs for Logical Reasoning", "WildEval/ZebraLogic"], open: "공개 문제는 1,000개다. 프로젝트의 이전 판정·보정에 사용된 ID와 겹치지 않는 수는 확인하지 못했다."}
refs:
- {id: "arXiv:2612.02307", title: "Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", url: "https://arxiv.org/abs/2612.02307", checked: "2026-12-13"}
- {id: "arXiv:2603.08727", title: "ARKV: Adaptive and Resource-Efficient KV Cache Management under Limited Memory Budget for Long-Context Inference in LLMs", url: "https://arxiv.org/abs/2603.08727", checked: "2026-12-13"}
- {id: "arXiv:2505.24133", title: "R-KV: Redundancy-aware KV Cache Compression for Reasoning Models", url: "https://arxiv.org/abs/2505.24133", checked: "2026-12-13"}
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", url: "https://arxiv.org/abs/2612.07603", checked: "2026-12-13"}
- {id: "arXiv:2502.01100", title: "ZebraLogic: On the Scaling Limits of LLMs for Logical Reasoning", url: "https://arxiv.org/abs/2502.01100", checked: "2026-12-13"}
- {id: "WildEval/ZebraLogic", title: "WildEval/ZebraLogic", url: "https://huggingface.co/datasets/WildEval/ZebraLogic/blob/main/README.md", checked: "2026-12-13"}
papers:
- {id: "arXiv:2603.08727", title: "ARKV: Adaptive and Resource-Efficient KV Cache Management under Limited Memory Budget for Long-Context Inference in LLMs", date: "2026-02", result: "LLaMA3·Qwen3 장문 평가에서 KV 메모리를 4배 줄이며 기준 정확도의 약 97%를 유지했다고 보고한다.", assumption: "프리필의 어텐션 통계와 디코딩 중 토큰 중요도로 원본·양자화·퇴거를 선택한다.", endpoint: "장·단문 과제 정확도와 KV 메모리 및 처리율.", open: "동일 상한의 GDN 활성 상태와의 공동 배분.", contradicts: ""}
- {id: "arXiv:2505.24133", title: "R-KV: Redundancy-aware KV Cache Compression for Reasoning Models", date: "2026-01 (v4)", result: "KV 캐시의 10%로 전체 캐시 성능의 거의 100%를 유지했다고 보고한다.", assumption: "추론 토큰의 중복도를 이용해 남길 KV를 결정할 수 있다.", endpoint: "수학 추론 데이터셋 두 개의 성능, KV 저장량 및 처리율.", open: "하이브리드에서 활성 상태와 KV 퇴거 사이의 요청별 교환.", contradicts: ""}
```

E-0111과 E-0082는 제공된 관측 요약을 근거로 사용했다. 원시 문항별 결과, 새 평가 문항 수, packed 엔진에서의 실제 교환 비용과 처리율, 그리고 각 상한에서 공개 대조법을 충실히 재현할 수 있는지는 확인되지 않았다.