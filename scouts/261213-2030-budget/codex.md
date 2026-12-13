```gaps
gaps:
- title: "오래된 생성 KV를 버린 뒤 순환 상태가 풀이의 중간값을 공급하는가"
  root_question: "고정 메모리의 하이브리드 모델에서 오래된 생성 KV를 퇴출할 때, FP32 순환 상태는 GGA+PW 상태보다 사라진 중간값을 이후 계산에 사용하는 확률을 5%p 이상 높여, 해당 KV 바이트를 상태 정밀도에 배정할 근거를 주는가?"
  contribution: "양성 결과는 순환 상태가 이후 조회를 제어하는 동시에 생성 중간값을 직접 공급할 수 있으며, 상태 정밀도가 이 대체 가능성을 바꾼다는 것을 보인다. 고정 예산 디코더 설계자는 이 경로가 확인된 생성 이력에 대해 KV 보존과 상태 보호를 맞바꾸는 정책을 시험할 근거를 얻는다."
  source_type: "bridge"
  source: "관측 O-new-1~3(2–4행)과 E-0100(11행)은 144.83 MB에서 기존 전환 정책의 여유가 작고 PK의 정답률이 73.6%에 머물며 상태 압축 손실도 크다는 근거다. 이를 빼면 목표 예산과 FP32↔GGA+PW 비교의 근거가 사라진다. 하이브리드 frontier 1·2행에 맞선다. arXiv:2609.33093 §4.1·부록 E를 빼면 동일 계열에서 이미 확인된 KV 중심 회상이라는 강한 기준 설명을 잃는다. arXiv:2611.01909 §4.2(문헌 지도 112–117행)를 빼면 순환 상태가 다른 KV를 조회하게 만들어 가짜 양성을 낼 수 있다는 핵심 대조가 사라진다. arXiv:2606.29522의 서로 다른 후속 연산 대조를 빼면 중간값을 실제로 사용한 경우와 이미 계산된 답을 전달한 경우를 구별하기 어렵다."
  first_pass: "1단계의 상태 기록 유지·제거 × KV 퇴출 교차를 교체했다. 독립적인 약화와 조회 경로 변경만 있어도 최초 WIN이 가능하다. 새 개입은 위치를 맞춘 두 순환 상태를 번갈아 이식한다. 양쪽에서 공통으로 쓰는 KV는 두 중간값 모두에 노출되지 않은 세 번째 이력에서 만들고, 후속 연산은 상태 스냅샷을 만든 뒤 공개한다."
  thesis: "D-092의 고정 예산 장출력 KV×상태 공동 최적화. 생성 이력을 줄여 활성 상태를 보호할 수 있는 인과적 조건을 검증한다."
  hypothesis: "FP32 상태는 앞서 계산한 값의 일부를 유지하며 GGA+PW의 반복 양자화는 그 신호를 약화시킨다. 공통 KV에서 상태 출처만 A↔B로 바꾸면 새로 제시한 연산의 결과가 해당 출처의 중간값을 따라 바뀐다. 출처에 맞는 결과에 부여한 확률의 상승폭이 FP32에서 GGA+PW보다 5%p 이상 크다고 예측한다."
  rival: "arXiv:2609.33093은 Qwen3.5-4B의 검색·갱신·통합에서 전체 이식 효과의 0.2–3.6%만 순환 상태 이식으로, 96–100%는 KV 이식으로 회복했다. arXiv:2611.01909의 조회 경로 설명은 상태 이식으로 조회 대상만 바뀔 수도 있음을 보인다. 반례로, 기존 교차에서 정답률이 상태 유지 시 KV 퇴출 전후 80→75%, 상태 제거 시 76→64%일 수 있다. 퇴출의 추가 손실은 7%p이고 다른 KV에 남은 값을 다시 찾는 데 실패했다면 후속 사용도 줄어든다. 최초 인과 WIN의 두 조건을 모두 충족한다. 별도 배치에서 FP32+퇴출이 6%p 앞서고 비용과 장입력 조건까지 통과해도, 일반적인 종료 개선으로 설명할 수 있다. 수리한 시험에서는 같은 설명 아래 온전한 KV 대조군은 통과할 수 있고 FP32가 종료를 더 잘 제어할 수도 있다. 그러나 공통 KV에 A와 B의 값이 모두 없고 연산도 상태 생성 뒤 정해지므로 A↔B에 맞춘 결과 확률 차이는 두 정밀도 모두 0에 가깝다. 따라서 FP32의 값 전달 조건과 FP32−GGA+PW의 +5%p 조건이 실패한다."
  estimand: "문항마다 두 정답 토큰에 대해 정규화한 B 결과의 확률을 q라고 할 때, d=(q[S_B]−q[S_A])/2로 둔다. 1차 추정량은 동일 문항·공통 KV에서 평균 d_FP32−d_GGA+PW다. d_FP32 자체가 양수인지도 확인해 저비트 역방향 효과만으로 WIN이 나오는 경우를 막는다."
  poc: "고정 AWQ W4 Qwen3.5-4B. 서로 다른 중간값을 가진 짝을 만들고 8,192토큰 시점까지 같은 길이로 재생한다. 두 값은 공통 프롬프트와 중립 KV에서 재계산하거나 읽을 수 없도록 배정한다. 뒤늦게 공개하는 연산은 피연산자 복사, 미리 계산된 답 재생, 실제 새 계산의 결과가 서로 다른 문항만 사용한다. 모든 이식군에서 중립 KIVI g128 KV, convolution cache, 위치, 질의 토큰을 고정한다. FP32 A/B와 GGA+PW A/B의 GDN 행렬만 하나씩 이식한다. 출처와 KV가 일치하는 양성 대조, 상태는 중립으로 두고 출처 KV만 이식하는 양성 대조, 무관한 중간값 이식 대조를 같은 문항에 둔다. 별도 개발 64쌍에서 온전한 문항의 계산 성공률 ≥80%, 출처 KV 대조의 방향성, 이식 재현성, 분산과 처리량을 확인한다. 이 조건을 통과한 형식에서 독립 평가 640쌍을 목표로 하고, 개발 분산이 높으면 사전에 최대 1,600쌍까지 산정한다. 평가 문항은 이식 결과로 선별하지 않는다. H200 유효 처리량 600토큰/s/GPU를 실측하면 640쌍은 약 12 GPU-h, 4 GPU에서 약 3시간이다. 1,600쌍은 약 30 GPU-h, 12 GPU에서 약 2.5시간이다. 두 추정은 대기와 계측 준비를 제외한다."
  win_kill: "WIN은 양성·무관 대조 통과, d_FP32의 paired 95% 하한 >0, 1차 추정량의 paired 95% 하한 >+5%p다. 5%p는 상태에 바이트를 옮기는 별도 서빙 비교를 열 만큼 큰 차이로 정한 기준이며 기존 논문의 효과를 차용한 값이 아니다. WIN이면 FP32 상태+생성 KV 퇴출과 압축 상태+해당 구간 KV 보존을 144.83 MB에서 맞붙인다. 저비용의 첫 대조는 해당 구간 전체를 보존하는 블록 퇴출이다. 동비용에서 이 대조가 손실을 없애면 상태를 이용한 새 퇴출법의 필요성은 사라진다. 실제 채택은 그 대조와 PK 및 가장 강한 적격 KV 코덱 조합을 상대로 16,384토큰 내 정답률과 장입력 비열등을 확인한 뒤 결정한다. 구간 상한이 +5%p 미만이면 이 코덱과 이력 조건에서 중간값 보존을 근거로 KV 바이트를 FP32 상태에 넘기는 선택지를 접는다. 구간이 기준을 가로지르면 미결이다. 양성 대조 실패, 적격 문항 부족, 상태 출처 격리 실패는 타당성 결과로 남긴다."
  arithmetic: "GDN 상태는 24×32×128²=12,582,912값이다. FP32 행렬은 50,331,648 B, frontier 2행의 5.784 b/value를 적용한 GGA+PW 추정치는 약 9.10 MB다. 공통 K4V4의 8,192토큰 페이로드는 67,108,864 B다. 따라서 메타데이터·BF16 꼬리·작업 공간 전 합계는 약 117.44 MB와 76.21 MB다. 원인 시험은 KV 내용을 고정하고 여유를 다른 데이터에 쓰지 않는다. 이후 서빙 비교에서는 약 41.23 MB의 차이를 실제 KV와 큐·인덱스·작업 공간에 배정하고 피크, 빌드·선택 비용, 처리량, 지연을 실측한다. 문항당 8,192토큰 이력 최대 5회에 양성 대조는 기존 스냅샷을 재사용한다. 640쌍은 약 2,620만 입력 토큰과 선형층 약 2.2×10^17 FLOPs이며 attention·코덱 비용은 처리량 계측에 포함한다. d_FP32−d_GGA+PW는 [−1,1]에 있다. 독립 문항 표준편차 0.50이면 640쌍의 95% 반폭은 약 3.9%p다. 표준편차 최악값 1이면 1,600쌍에서 약 4.9%p다. 기존 논문의 회복률이나 PK의 23.6% 상한 도달률을 이 시험의 기대 효과나 분산으로 사용하지 않는다."
leads:
- "독립 대안은 arXiv:2612.13272의 방향성 지우기를 이용해 최근 수정이 훼손한 오래된 값을 KV에 남기는 정책이다. 같은 층·같은 노름의 가짜 복구보다 실제 지워진 성분 복구가 우세했다는 근거는 순수 GDN의 합성 수정 과제에서 나왔다. 고정 W4 장출력에서 이 실패가 자연 발생하며 PK 손실의 유의미한 몫을 차지한다는 관측과, 미래 정답을 보지 않고 손상된 KV 구간을 식별할 실행 규칙이 아직 없다."
```

```searches
searches:
- query: "LLM hybrid linear attention generated scratchpad counterfactual swap recurrent state same query identify answer identity reasoning KV cache content"
  where: "웹 검색 및 arXiv 원문"
  hits: ["arXiv:2609.33093 How Linear Attention Remembers", "arXiv:2608.27265 SCIT: Testing Causal Cache Carriers in Latent Chain-of-Thought Models"]
  open: "같은 Qwen 계열의 회상·통합에는 KV 중심 설명이 강하다. SCIT는 캐시 이식의 대조 설계를 보여 주지만 기존 GDN 활성 상태의 정밀도에 따른 생성 중간값 대체를 시험하지 않았다."
- query: "arxiv causal state swap chain of thought counterfactual intermediate values patches hidden state reasoning scratchpad activation patching arithmetic token operands"
  where: "웹 검색 및 arXiv 원문"
  hits: ["arXiv:2606.29522 When Does Activation Steering Change What a Model Computes From?"]
  open: "새 연산을 실제로 적용했는지 가리는 대조를 제공한다. 학습된 잔차 표현 개입에서 고정된 하이브리드 모델의 순환 캐시로 결과를 옮길 수 있는지는 열려 있다."
- query: "\"recurrent state\" \"scratchpad\" \"KV\" counterfactual reasoning after:2026-12-09 before:2026-12-14 arxiv"
  where: "웹 검색. frontier 갱신 이후 확인"
  hits: []
  open: "이 검색에서 중립 KV와 후발 연산을 고정하고 GDN 활성 상태 정밀도만 교차한 후속 결과를 확인하지 못했다."
refs:
- {id: "arXiv:2609.33093", title: "How Linear Attention Remembers", url: "https://arxiv.org/html/2609.33093v1", checked: "2026-12-13"}
- {id: "arXiv:2611.01909", title: "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", url: "https://arxiv.org/html/2611.01909v1", checked: "2026-12-13"}
- {id: "arXiv:2608.27265", title: "SCIT: Testing Causal Cache Carriers in Latent Chain-of-Thought Models", url: "https://arxiv.org/html/2608.27265v1", checked: "2026-12-13"}
- {id: "arXiv:2606.29522", title: "When Does Activation Steering Change What a Model Computes From?", url: "https://arxiv.org/html/2606.29522v2", checked: "2026-12-13"}
papers:
- {id: "arXiv:2609.33093", title: "How Linear Attention Remembers", date: "2026-09", result: "Qwen3.5-4B의 세 조건에서 순환 상태 이식은 전체 출처 이식 효과의 0.2–3.6%, KV 이식은 96–100%를 회복했다.", assumption: "질의 직전의 캐시 출처 교환으로 정답 정체성을 운반하는 메모리를 가릴 수 있다.", endpoint: "검색·최신값·통합의 출처 답변과 로그 확률 차이. 부록 E에 약 4K 입력 조건 포함.", open: "자연 생성 중간값, 후발 연산, 활성 상태 정밀도 및 고정 바이트 배분.", contradicts: ""}
- {id: "arXiv:2608.27265", title: "SCIT: Testing Causal Cache Carriers in Latent Chain-of-Thought Models", date: "2026-08", result: "CODI-GPT2 계열 산술에서는 후기 값 캐시가 주된 전달 경로였다. 별도 8B 이단계 산술 셀에서는 잠재 꼬리 이식의 목표 선택률이 0, 프롬프트 KV 이식은 1.00이었다.", assumption: "같은 정답과 부분값·단일 토큰 대조를 통과해야 계산 내용을 운반했다고 할 수 있다.", endpoint: "반사실 목표 선택, 생성 답변 전달, 대응되는 캐시 제거 효과.", open: "명시적 장출력의 GDN 활성 상태와 저비트 쓰기 손실.", contradicts: ""}
- {id: "arXiv:2606.29522", title: "When Does Activation Steering Change What a Model Computes From?", date: "2026-09", result: "학습한 상태 추적 모델 두 조건에서 rank-16 편집 후 다음 상태 일치율은 0.80과 0.91, 무작위·직교 대조는 약 0.02였다.", assumption: "후속 연산을 바꿨을 때 새 결과가 편집된 값에 맞게 바뀌어야 실행 가능한 중간값의 전달로 볼 수 있다.", endpoint: "별도 상태 추적 과제에서 반사실 값에 연산을 적용한 다음 상태 일치율.", open: "사전학습 하이브리드 모델의 자연 장출력과 런타임 캐시 예산으로의 적용.", contradicts: ""}
```

**미확인 증거**  
O-new와 E-0100의 원시 롤아웃은 재검증하지 않았다. 출처가 격리된 문항의 적격 수, GGA+PW 이식의 재현성, H200 유효 처리량과 패킹 후 피크 메모리는 모두 측정 전이다. 제안한 시험은 중간값의 전달 경로를 판정한다. 장출력 정답률과 서빙 비용에서의 채택 여부는 후속 동비용 비교가 판정한다.