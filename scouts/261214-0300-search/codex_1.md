```first_pass
first_pass:
- question: >-
    여러 메모리 상한에서 출력이 길어질 때, 현재 토큰 수와 KV·상태 설정이 같아도
    이전 압축 순서에 따라 다음에 줄여야 할 메모리가 바뀌고, 그 이력을 반영하면
    MATH 또는 ZebraLogic 정답률을 같은 비용에서 3%p 이상 높일 여지가 있는가?
  source: >-
    관측 7행 E-0111. 144.83 MB에서 점진적 KV 압축과 FP32 상태를 쓴 PK는
    60.3%, KV3를 유지하다가 상태를 압축한 LS는 60.7%였다. 두 전환을 결합한
    LSP_pm은 55.3%로 PK보다 5.0%p 낮았다 [95% CI −7.1, −2.8].
    기존 다섯 후보의 교차검증 오라클도 PK 대비 −0.2%p였다.
    가장 가까운 선행 시도는 이 LSP_pm과 관측 4행 E-0117이다. E-0117에서
    짧은 고정 토큰 재생의 선택 손실은 작았다. E-0082(98행)에서도 기존 GGA
    비트폭에서는 상태 오류가 KV에 남긴 장기 영향이 거의 없었다.
  rival: >-
    Frontier 하이브리드 1행 Joint KV-Cache and Recurrent-State Quantization
    (§§4.4, 7.1, 8), 2행 GGA+PW (§4.3, 표 7), W/KV dense 5행 PM-KVQ
    (§§3.1–3.2). 이 결과들에서 도출되는 비교 가설은 예산과 길이별로 사전
    보정하고 상태 정밀도를 우선 보호하면, 앞선 압축 순서가 달라도 다음
    두 할당의 우열은 실용적으로 같다는 것이다. 대안 가설은 앞서 낮은
    정밀도의 GDN 상태에서 만들어진 키가 KV에 남아, 같은 정밀도로 전환한
    뒤에도 이후에 같은 KV 블록을 더 압축할 때 정답률 손실이 커진다는
    것이다. arXiv:2612.01267 §§2, 4는 상류 상태가 검색 키를 만드는 경로를
    보여준다. 장문 추론에서 그 경로가 다음 할당의 순위를 바꾼다는 예측은
    미검증이다.
  test: >-
    144.83 MB와 125·150 MB에서 먼저 기존 코덱으로 두 경로가 모두 16,384
    출력 토큰까지 상한을 지킬 수 있는지 확인한다. 같은 W4 Qwen3.5-4B에서
    새 MATH·ZebraLogic 문항의 동일한 접두 토큰을 재생한다. 같은 길이의
    두 구간에 상태 우선 압축과 KV 우선 압축을 반대 순서로 적용하고,
    같은 토큰 위치의 같은 KV 블록별 비트폭·상태 형식으로 합류시킨다.
    각 이력에서 동일한 두 후속 선택을 실행한다. 하나는 상태 정밀도를
    지키고 KV를 더 줄이며, 다른 하나는 KV를 지키고 상태를 더 줄인다.
    KV 그룹 구성과 재인코딩 횟수를 맞추고, 동일 배치·GPU에서 전환 버퍼를
    포함한 실측 최대 바이트, 연산량, 토큰 지연을 맞춘다. 동일 난수로 자유
    생성을 이어가며 과제·상한별 정답률, 16K 미완료율, 출력 유형과 길이,
    공통 접두사 직후 다음 토큰 로짓을 기록한다. 두 이력에서 우열이
    뒤집히고, 두 후속 선택만 허용한 사후 상한이 이력 없이 고른 최선의
    선택보다 3%p 이상 높을 때 이력을 보존하는 탐색을 검토한다. 이득의
    신뢰구간 상한이 3%p 미만이면 같은 현재 설정으로 합류한 경로를
    합치는 탐색을 유지한다. 그 사이면 판정을 보류한다. 사후 상한은
    탐색 가능성 진단에만 쓰며, 실제 방법의 채택은 새 문항에서 예산별
    최선의 PK·LS·정적 셀과 비교하고 HELMET 16·32·64K 및 RULER-hard의
    무손실 조건을 확인한 뒤 판단한다.
```

```searches
searches:
- query: "hybrid recurrent state KV cache joint allocation, precision history, Qwen3.5, long decode"
  where: "arXiv 초록·본문"
  hits: ["arXiv:2611.38968", "arXiv:2610.39931", "arXiv:2612.01267"]
  open: "공동 압축의 단기 손실, 상태 할당, 검색 키 생성 경로를 각각 확인했다. 동일 설정으로 합류한 압축 이력끼리 다음 할당의 우열을 비교한 결과는 찾지 못했다."
- query: "progressive KV quantization, fixed byte budget, long CoT, non-termination"
  where: "arXiv 초록·본문"
  hits: ["arXiv:2505.18610", "arXiv:2610.05685"]
  open: "KV 압축을 길이에 따라 바꾸거나 예산별로 보정한다. 같은 바이트를 순환 상태에 줄 때의 장문 정답률은 비교하지 않았다."
- query: "2026-12-09 이후 hybrid KV recurrent state allocation, mixed precision serving, decode memory budget"
  where: "웹 검색 후 arXiv 원문 확인, 2026-12-14까지"
  hits: ["arXiv:2612.14202", "arXiv:2612.15818"]
  open: "12월 9일 신규 공개분까지 확인했다. 이후 검색에서도 W4 하이브리드 모델의 장문 생성에서 여러 상한에 걸쳐 KV와 상태를 공동 재할당한 비교는 찾지 못했다."
refs:
- {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968v1", checked: "2026-12-14"}
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931v1", checked: "2026-12-14"}
- {id: "arXiv:2612.01267", title: "How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?", url: "https://arxiv.org/abs/2612.01267", checked: "2026-12-14"}
- {id: "arXiv:2505.18610", title: "PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs", url: "https://arxiv.org/html/2505.18610v1", checked: "2026-12-14"}
- {id: "arXiv:2610.05685", title: "Spend Bytes on Breadth: Precision-Count Trade-offs for Decode-Time KV Compression in Long Chain-of-Thought Reasoning", url: "https://arxiv.org/abs/2610.05685", checked: "2026-12-14"}
- {id: "arXiv:2612.14202", title: "Unifying Mixed-Precision KV Cache Policies for LLM Serving with Allotrope", url: "https://arxiv.org/abs/2612.14202", checked: "2026-12-14"}
- {id: "arXiv:2612.15818", title: "Healing Unlocks Deep Cross-Layer KV Cache Compression", url: "https://arxiv.org/abs/2612.15818", checked: "2026-12-14"}
papers:
- {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", date: "2026-11", result: "4B의 KV4+S6+오차 피드백은 GSM8K 55.5% 대 BF16 60.0%, 고정 토큰 손실 +0.044 nats.", assumption: "장문 메모리 곡선은 짧은 구간에서 측정한 손실을 고정해 외삽한다.", endpoint: "GSM8K 200문항, 고정 토큰 언어모델 손실, 4K·16K 검색.", open: "생성 중 여러 예산에서의 할당 순서와 전환 시 실제 피크 메모리.", contradicts: ""}
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", date: "2026-10", result: "4B에서 GGA@4+PW-S8 69.83% 대 STEP@4+PW-S8 63.67%, 상태 값당 5.784 대 5.790비트.", assumption: "상태 헤드 비트폭과 최근 쓰기 큐를 정해 두고 KV 설정을 고정한다.", endpoint: "4B·9B 장문 추론 7개 과제, 최대 100K 출력.", open: "KV와 같은 예산에서 생성 중 상태 비트폭을 바꿀 때의 우열.", contradicts: ""}
- {id: "arXiv:2612.01267", title: "How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?", date: "2026-12", result: "상류 순환층이 검색 키 구성에 관여했다. 4B 상태 저장량은 48.0→12.4 MiB, 고정 입력 다음 토큰 일치율은 98.78%. 추론을 끈 생성 5개 과제 평균은 62.3% 대 FP32 62.9%.", assumption: "단일 순환층의 오차 전파 경계는 동일 입력을 가정한다.", endpoint: "연상 검색 개입, 고정 입력 로짓, 짧은 자유 생성.", open: "장문 추론 중 상태 정밀도가 이후 KV의 유용성과 다음 할당의 우열을 바꾸는지.", contradicts: ""}
- {id: "arXiv:2505.18610", title: "PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs", date: "2025-05", result: "70B AIME-2024, 2비트 목표 KV 예산에서 64.79% 대 KIVI 51.88%, FP16 69.14%.", assumption: "블록별 민감도를 사전 보정하고 캐시가 자라면 정밀도를 단계적으로 낮춘다.", endpoint: "장문 추론 pass@1, 해당 70B 비교는 배치 12·16.", open: "상태와 공유하는 런타임 상한에서 다음 압축 대상을 고르는 문제.", contradicts: ""}
- {id: "arXiv:2610.05685", title: "Spend Bytes on Breadth: Precision-Count Trade-offs for Decode-Time KV Compression in Long Chain-of-Thought Reasoning", date: "2026-10", result: "같은 KV 바이트에서 18개 조건 중 17개에서 퇴출만 하는 방법을 이겼다. 가장 작은 Qwen3-8B 예산의 AIME 토큰 상한 도달률은 91%→40%.", assumption: "모델·예산별 비트폭을 60개 문제로 보정한다.", endpoint: "모델 3종의 수학·과학 4개 과제에서 정답률과 종료 양상.", open: "같은 바이트를 순환 상태 보존에 쓰는 선택과의 비교.", contradicts: ""}
- {id: "arXiv:2612.14202", title: "Unifying Mixed-Precision KV Cache Policies for LLM Serving with Allotrope", date: "2026-12", result: "FP8 서빙 기준 대비 처리량 최대 3.81배.", assumption: "KV 정책을 공통 포맷·저장소·어텐션 백엔드에서 실행한다.", endpoint: "정책 9종, 모델 4종, GPU 플랫폼 2종의 서빙 성능.", open: "순환 상태까지 포함한 다음 정밀도 선택과 그 정확도 효과.", contradicts: ""}
- {id: "arXiv:2612.15818", title: "Healing Unlocks Deep Cross-Layer KV Cache Compression", date: "2026-12", result: "LongBench에서 27배 압축 시 평균 점수 97.7% 유지, 생성은 1.6–2.3배 느림.", assumption: "가중치를 고정하고 레이어 간 KV를 공유하는 변환을 사전 학습한다.", endpoint: "모델 3종의 LongBench와 장문 검색, 생성 속도.", open: "같은 지연 및 메모리에서 기존 코덱으로 KV와 순환 상태를 공동 할당하는 비교.", contradicts: ""}
```