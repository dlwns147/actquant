```first_pass
first_pass:
- question: "144.83 MB 안에서 긴 답을 생성할 때, FP32 순환 상태가 오래된 풀이 중간 결과의 KV를 대체해 해당 KV를 버려도 정답률 손실을 5%p 이상 줄인다면, 생성 KV를 더 많이 남기는 대신 순환 상태에 메모리를 우선 배정해야 하는가?"
  source: "observations.md 2–4행 O-new-1~3. 기준 출력 길이까지 알려 준 선택기의 PK 대비 차이는 −0.5%p [−1.5, +1.7]였다. 같은 문항에서 PK의 정답률은 73.6%, 예산 제한이 없는 W4 기준 A0는 96.3%였고, PK의 23.6%가 생성 상한에 걸렸다. A0 수치는 문항 선별로 높아진 화면값이다. E-0100(11행)에서는 순환 상태 압축의 손실이 KV4→KV3보다 컸다. 이 결과는 두 메모리의 대체 가능성을 직접 검증하지 않았다."
  rival: "하이브리드 frontier 1·2행(HybridQuant, GGA+PW)과 장출력 KV frontier 5행(PM-KVQ). 직접적인 경쟁 설명은 Random Attention §5 및 부록 D의 텍스트 재진술·헤드 간 중복과 What Attention Recalls and Recurrence Controls §5의 기능 분리다. 이 설명을 풀이 이력에 적용하면, 같은 KV와 같은 토큰 접두부에서 오래된 중간 결과를 담은 KV를 삭제했을 때 그 결과의 순환 상태 기여분까지 지워도 삭제 손실은 거의 커지지 않아야 한다. 상태가 KV를 대체한다면 두 경로를 함께 지웠을 때 같은 중간 결과를 이후 풀이에서 올바르게 사용하는 비율과 최종 정답률이 더 크게 떨어져야 한다. GateSight는 순환 신호로 중요한 KV를 예측하지만 이 대체 효과는 검사하지 않았다."
  test: "새 MATH·ZebraLogic 문항에서 AWQ W4 고정 Qwen3.5-4B의 같은 생성 접두부를 네 번 이어 간다. 뒤에서 다시 쓰이는 중간 결과 한 구간을 정하고, 그 구간의 KV 유지·삭제와 순환 상태 기록 유지·제거를 교차한다. 상태 제거는 같은 토큰을 재생하면서 해당 구간의 GDN 쓰기만 차단해 만들고, 분기 시 나머지 KV와 위치를 동일하게 고정한다. 관련 없는 동일 길이 구간과 무개입 재생을 대조군으로 둔다. 16,384토큰 내 최종 정답률에서 KV 삭제의 추가 손실이 상태 기록을 지웠을 때 5%p 이상 커지고 해당 중간 결과의 후속 사용도 함께 악화되면 상태의 대체 효과를 지지한다. 효과 구간 전체가 ±5%p 안이면 두 메모리에 독립적인 보존 정책을 적용한다. 배치 채택은 별도 비교로 판정한다. 프롬프트와 최근 KV를 보호한 FP32 상태+생성 KV 퇴출 방식과, 개발 문항에서 고른 최강 대조군(PK, 정적 KV×상태, PM-KVQ, SealKV, BreadthKV 및 GGA+PW 조합)을 같은 장치·배치에서 비교한다. 스케일·큐·인덱스·작업 공간을 포함한 실측 피크 144.83 MB/시퀀스와 같은 생성 상한을 적용한다. 새 MATH에서 최소 5%p 개선, paired 95% 하한 >0, ZebraLogic과 장입력 HELMET/RULER-hard에서 비열등, 디코드 처리량과 지연 악화 없음이면 FP32 상태 우선 방식을 채택한다. 기준에 미달하면 대조군을 유지한다."
```

```searches
searches:
- query: "arxiv R-KV 2505.24133 LazyEviction 2506.15969 Random Attention 2609.03430 long reasoning cache eviction KV output accuracy"
  where: "웹 검색 및 arXiv 원문"
  hits: ["arXiv:2609.03430 Random Attention: Rethinking KV Cache Eviction for Efficient Reasoning", "arXiv:2506.15969 LazyEviction: Lagged KV Eviction with Attention Pattern Observation for Efficient Long Reasoning"]
  open: "생성 이력 퇴출의 강한 대조군을 확인했다. Random Attention의 실제 MATH 결과에서 텍스트 재진술의 기여는 추론으로 남았고 순환 상태와의 교차 개입은 없었다."
- query: "arxiv post-training hybrid recurrent state aware KV eviction existing Qwen Gated DeltaNet recurrent redundancy state attention removal"
  where: "웹 검색 및 arXiv 원문"
  hits: ["arXiv:2610.14754 GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs", "arXiv:2609.04434 What Attention Recalls and Recurrence Controls in Hybrid Language Models", "arXiv:2612.06276 Not Every Token Deserves Softmax"]
  open: "GateSight는 프롬프트 KV의 효용을 예측한다. 기능 분리 연구는 프롬프트에서 정확한 회상과 행동 제어를 교차 검증했다. Ark는 토큰별 메모리 라우팅을 학습한 별도 구조다. 고정 가중치 모델의 생성 중간 결과에 관한 대체 효과는 남아 있다."
- query: "Trans-KV streaming quantizer every global cache position arxiv December 2026 low bit KV long reasoning"
  where: "웹 검색 및 arXiv 원문. 2026-12-09 frontier 갱신 이후 확인"
  hits: ["arXiv:2612.16389 Trans-KV: Geometry-Decoupled Dual-Regime Streaming Quantization for Heterogeneous Long-Context KV Caches", "arXiv:2612.02036 SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference"]
  open: "12월 10일자 Trans-KV는 모든 위치를 유지하는 최신 비교점이다. 실측 지연과 장출력 검증을 갖춘 고정 W4 하이브리드 결과는 확인하지 못했다. SealKV는 강한 장출력 KV 대조군이다."
- query: "ReplaySSM Liou arxiv recurrent Gated DeltaNet active state ReplaySSM cache recent inputs fixed budget reasoning"
  where: "웹 검색 및 arXiv 원문"
  hits: ["arXiv:2610.13778 ReplaySSM: Cache SSM Inputs, Not State", "arXiv:2608.30310 Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs"]
  open: "상태 갱신 트래픽과 프리픽스 체크포인트를 줄일 수 있다. 활성 상태와 생성 KV가 같은 중간 결과를 보존하는지는 검증하지 않았다."
- query: "arxiv December 2026 hybrid Qwen3.5 joint recurrent state KV cache quantization fixed memory generation StateTier 2612.07603 Plane"
  where: "웹 검색 및 arXiv 원문"
  hits: ["arXiv:2612.07603 Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", "arXiv:2612.02307 Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual"]
  open: "StateTier는 실행 중인 상태의 정밀도를 보호할 근거를 제공한다. 단일 활성 시퀀스에서 생성 KV를 줄여 확보할 수 있는 정확도 이득은 열린 비교다."
refs:
- {id: "arXiv:2609.03430", title: "Random Attention: Rethinking KV Cache Eviction for Efficient Reasoning", url: "https://arxiv.org/html/2609.03430v2", checked: "2026-12-13"}
- {id: "arXiv:2609.04434", title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models", url: "https://arxiv.org/html/2609.04434v1", checked: "2026-12-13"}
- {id: "arXiv:2610.14754", title: "GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs", url: "https://arxiv.org/html/2610.14754v1", checked: "2026-12-13"}
- {id: "arXiv:2610.05685", title: "Spend Bytes on Breadth: Precision–Count Trade-offs for Decode-Time KV Compression in Long Chain-of-Thought Reasoning", url: "https://arxiv.org/html/2610.05685v2", checked: "2026-12-13"}
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", url: "https://arxiv.org/html/2612.07603v2", checked: "2026-12-13"}
- {id: "arXiv:2612.02036", title: "SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference", url: "https://arxiv.org/html/2612.02036v1", checked: "2026-12-13"}
- {id: "arXiv:2612.16389", title: "Trans-KV: Geometry-Decoupled Dual-Regime Streaming Quantization for Heterogeneous Long-Context KV Caches", url: "https://arxiv.org/html/2612.16389v1", checked: "2026-12-13"}
- {id: "arXiv:2612.04321", title: "Unwrite: Deleting Records from Linear Attention Memory without Replay", url: "https://arxiv.org/abs/2612.04321", checked: "2026-12-13"}
- {id: "arXiv:2610.13778", title: "ReplaySSM: Cache SSM Inputs, Not State", url: "https://arxiv.org/abs/2610.13778", checked: "2026-12-13"}
papers:
- {id: "arXiv:2609.03430", title: "Random Attention: Rethinking KV Cache Eviction for Efficient Reasoning", date: "2026-09", result: "프롬프트를 보호한 무작위 퇴출이 4개 모델과 6개 추론 과제에서 최강 대조군과 비슷했고, vLLM 처리량은 32–43% 높았다.", assumption: "생성 텍스트의 재진술과 헤드별 KV 복제가 오래된 생성 KV의 손실을 완충한다.", endpoint: "추론 정답률, 퇴출 처리량, 삽입된 단일 사실의 회상.", open: "실제 풀이에서 텍스트 재진술의 기여를 단독으로 조작하지 않았다. 하이브리드 순환 상태의 기여도 열려 있다.", contradicts: ""}
- {id: "arXiv:2609.04434", title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models", date: "2026-09", result: "정확한 검색은 KV만 보존하면 전체 정확도의 64–98%가 남았고 순환 상태만 보존하면 0이었다. 응답 언어는 순환 상태만 보존했을 때 70–80%의 정확도로 유지됐다.", assumption: "주소로 찾는 정보와 생성 행동을 조절하는 정보는 서로 다른 메모리 경로에 의존한다.", endpoint: "Qwen3.5·Falcon-H1의 접두부 분리 및 상태 교환 후 회상, 응답 언어, 페르소나.", open: "모델이 직접 생성한 중간 결과를 수천 토큰 뒤 풀이에 다시 사용하는 경우에도 기능 분리가 유지되는가.", contradicts: ""}
- {id: "arXiv:2610.14754", title: "GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs", date: "2026-10", result: "KV 10% 보존 시 두 Qwen3.8 모델과 두 벤치마크의 네 조합에서 KVzip보다 9.5–47.2점 높았다. 다섯 방법 중 세 조합에서 가장 높았다.", assumption: "GDN 쓰기 강도와 감쇠 신호로 나중에 유용할 프롬프트 KV를 가려낼 수 있다.", endpoint: "SCBench·RULER-4096, 최대 262K 입력의 프롬프트 KV 압축.", open: "생성 이력에서 상태 정밀도를 바꾸면 같은 KV의 인과적 효용도 바뀌는가.", contradicts: ""}
- {id: "arXiv:2610.05685", title: "Spend Bytes on Breadth: Precision–Count Trade-offs for Decode-Time KV Compression in Long Chain-of-Thought Reasoning", date: "2026-10", result: "동일 KV 바이트에서 보정된 BreadthKV는 고정 4비트보다 +4.5%p [3.2, 5.8], 고정 2비트보다 +0.4%p [−0.2, 1.0]였다.", assumption: "기존 토큰을 더 낮은 정밀도로 더 많이 보존하면 충분한 추론 이력을 남길 수 있다.", endpoint: "세 추론 모델의 32K 상한 정답률과 상한 도달률. 프롬프트는 보호한다.", open: "같은 총 바이트에서 순환 상태로 옮긴 바이트가 생성 KV에 남긴 바이트보다 가치 있는가.", contradicts: ""}
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", date: "2026-12", result: "Qwen3.5-9B MATH-500에서 BF16 활성 상태는 FP32보다 11.1%p 낮았다. FP32 활성 상태와 INT8 체크포인트 조합은 다중 턴 처리량을 최강 정확 상태 SGLang 설정 대비 최대 2.2배 높였다.", assumption: "한 번 양자화한 체크포인트 오차는 수축하지만 매 토큰 쓰기 오차는 누적된다.", endpoint: "16K 상한 MATH-500과 다중 턴 서빙 정확도·처리량.", open: "체크포인트 여유가 없는 활성 디코드에서 FP32 상태를 유지하기 위해 어떤 생성 KV를 포기할 수 있는가.", contradicts: ""}
- {id: "arXiv:2612.02036", title: "SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference", date: "2026-12", result: "2비트 KV는 6.6배 압축에서 6개 과제 평균 0.37–3.81%p 손실, 64K 피크 디코드 처리량은 BF16의 최대 3.44배였다.", assumption: "완성된 블록에서 공통 오프셋을 한 번 저장하면 각 토큰의 차이를 더 정확하게 코딩할 수 있다.", endpoint: "Qwen3 계열의 추론·코딩·검색 점수와 vLLM 처리량.", open: "고정 W4 하이브리드에서 활성 상태까지 포함해 피크를 맞추면 생성 KV 퇴출보다 좋은가.", contradicts: ""}
- {id: "arXiv:2612.16389", title: "Trans-KV: Geometry-Decoupled Dual-Regime Streaming Quantization for Heterogeneous Long-Context KV Caches", date: "2026-12", result: "384 B/토큰/KV 헤드에서 2비트 KIVI형 대비 attention 출력 NMSE를 Gemma-4 두 모델에서 64.8%와 81.2% 줄였다. 448 B 설정은 16K 입력 이하 집계에서 2%p 비열등 기준을 충족했다.", assumption: "블록의 K–V 정렬과 접두부 쿼리가 전체 위치를 보존하는 양자화를 안내한다.", endpoint: "Gemma-4 문서 기반 과제, 저장량 및 단일 요청 지연.", open: "장출력과 활성 순환 상태는 검증하지 않았다. 비융합 디코더는 단일 요청에서 BF16보다 느렸다.", contradicts: ""}
- {id: "arXiv:2612.04321", title: "Unwrite: Deleting Records from Linear Attention Memory without Replay", date: "2026-12", result: "세 순환 모델에서 삭제 후 답변이 재생 방식과 일치했고, 한 하이브리드에서는 attention 마스킹만 적용했을 때보다 기록의 효과를 더 많이 제거했다. Gated DeltaNet 1.3B의 삭제는 약 1.4 ms였다.", assumption: "기록을 읽지 않은 반사실 상태를 이어 가면 이후 토큰에 남는 간접 영향까지 포착할 수 있다.", endpoint: "기록 삭제 후 응답과 삭제 지연.", open: "자연 생성 풀이에서 같은 중간 결과가 KV와 순환 상태 사이에서 대체 가능한지, 삭제의 장출력 정답률 효과가 얼마인지는 열린 문제다.", contradicts: ""}
- {id: "arXiv:2610.13778", title: "ReplaySSM: Cache SSM Inputs, Not State", date: "2026-10", result: "배치 256의 네 하이브리드 모델에서 튜닝된 vLLM 대비 일반 디코드가 1.20–1.47배 빨라졌다.", assumption: "출력 계산과 상태 체크포인트 업데이트를 분리하면 낮은 읽기 정밀도의 반올림 오차가 다음 상태 갱신으로 들어가지 않는다.", endpoint: "Mamba-2·Gated DeltaNet vLLM 디코드 처리량과 상태 정밀도 비교.", open: "같은 실측 피크에서 이 표현이 생성 KV와 활성 상태의 정확도 교환을 얼마나 개선하는가.", contradicts: ""}
```