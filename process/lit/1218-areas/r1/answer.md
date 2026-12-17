2026-12-18 기준 문헌 지도에 없는 논문 10편을 확인했다. **Plane이 인용한 key-side PCA 우위는 SPARE v1 Figure 4(b)에서 확인된다.** 같은 데이터, head별 rank, 요청당 12 MiB의 고정 state 예산에서 write compensation을 끈 비교다. SPARE v2 Table 3은 input PCA와 state PCA의 별도 비교다. 이 결과로 Plane의 공유 value basis와 적응형 residual을 함께 썼을 때의 성능 순위까지 정할 수는 없다. [SPARE v1](https://arxiv.org/html/2611.07552v1), [SPARE v2](https://arxiv.org/html/2611.07552v2), [Plane §2.2](https://arxiv.org/html/2612.02307)

Plane의 직접 비교에서 Qwen3.5-4B INT8 Plane은 4K RULER 95.92, LongBench 38.318을 기록했다. PACE-4는 각각 96.06과 39.008로 더 높았고, 추정 state 저장량도 더 컸다. Plane의 9.49× 수치는 Qwen3.5-2B 배치 64의 상주 recurrent state 기준이다. 작업 공간과 CUDA Graph 버퍼를 포함한 recurrent 메모리 상한에서는 5.72×였다. 조사한 논문에서 Qwen3.5-4B W4 고정, 동일한 실측 peak runtime memory, 8–16K 자유 생성과 장문 입력을 함께 맞춘 KV·state 비교는 확인하지 못했다. 코드 공개는 문서 링크로 확인했으며 수치는 논문 보고값이다. [Plane Tables 2, 4 및 §5.1](https://arxiv.org/html/2612.02307)

```searches
searches:
- {query: "2026-12-18 | 2612.02307 recurrent state quantization SPARE Gated DeltaNet low rank compression", where: "web / arXiv HTML, Plane §2.2 citation to SPARE v1", hits: ["arXiv:2612.02307 Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", "arXiv:2611.07552 SPARE", "arXiv:2611.14246 SinkState"], open: "공유 value basis+adaptive residual과 고정 key projection의 동일 모델·동일 state 예산 비교는 미확인."}
- {query: "2026-12-18 | recurrent state compression quantization Gated DeltaNet December 2026, through 2026-12-18", where: "web / arXiv / OpenReview domain search", hits: ["arXiv:2612.12939 Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention", "arXiv:2612.02307 Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual"], open: "검색에서 12월 8일 이후 더 가까운 논문은 확인되지 않았다. 색인 지연 가능성이 있다."}
- {query: "2026-12-18 | recurrent state quantization Qwen PACE STEPQuant DAMP GGA LeapQuant LoReS", where: "web / arXiv HTML / GitHub StateQuant and LoReS", hits: ["arXiv:2611.01864 Quantizing Recurrent Language Models Is Easier Than You Think", "arXiv:2610.39931 Low-Bit GDN Recurrent-State Quantization", "arXiv:2610.29545 PACE", "arXiv:2609.38169 STEPQuant", "arXiv:2609.38166 LeapQuant"], open: "명목 비트, 부가 저장량 포함 비트, 실측 peak memory가 논문마다 다르다. Plane의 PACE 비교는 reference simulator 기반."}
- {query: "2026-12-18 | low rank recurrent states linear attention Nazari Rusch state compression basis Sun", where: "web / arXiv HTML and version history", hits: ["arXiv:2602.04852 On State Reduction in Linear Attention", "arXiv:2602.02195 State Rank Dynamics in Linear Attention LLMs"], open: "perplexity, retrieval, head 제거의 결과는 각각 해당 endpoint에 한정된다."}
refs:
- {id: "arXiv:2612.12939", title: "Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention", url: "https://arxiv.org/html/2612.12939", checked: "2026-12-18"}
- {id: "arXiv:2612.02307", title: "Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", url: "https://arxiv.org/html/2612.02307", checked: "2026-12-18"}
- {id: "arXiv:2611.14246", title: "SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving", url: "https://arxiv.org/html/2611.14246", checked: "2026-12-18"}
- {id: "arXiv:2611.07552", title: "SPARE: State-Aware Recurrent Memory Compression for Efficient Hybrid Language Models", url: "https://arxiv.org/html/2611.07552v2", checked: "2026-12-18"}
- {id: "arXiv:2611.07552v1", title: "SPARE: Fast Linear Attention Decoding with Compact Recurrent States", url: "https://arxiv.org/html/2611.07552v1", checked: "2026-12-18"}
- {id: "arXiv:2611.01864", title: "Quantizing Recurrent Language Models Is Easier Than You Think", url: "https://arxiv.org/html/2611.01864", checked: "2026-12-18"}
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931", checked: "2026-12-18"}
- {id: "arXiv:2610.29545", title: "PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States", url: "https://arxiv.org/html/2610.29545", checked: "2026-12-18"}
- {id: "arXiv:2609.38169", title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization", url: "https://arxiv.org/html/2609.38169", checked: "2026-12-18"}
- {id: "arXiv:2609.38166", title: "LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization", url: "https://arxiv.org/html/2609.38166", checked: "2026-12-18"}
- {id: "arXiv:2602.04852", title: "On State Reduction in Linear Attention", url: "https://arxiv.org/html/2602.04852", checked: "2026-12-18"}
- {id: "arXiv:2602.02195", title: "State Rank Dynamics in Linear Attention LLMs", url: "https://arxiv.org/html/2602.02195", checked: "2026-12-18"}
papers:
- id: "arXiv:2612.12939"
  title: "Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention"
  date: "2026-12"
  result: "Table 1, GDN 1.3B, 30% 채널 유지. 2K Corrected Fisher의 retrieval 평균 38.88, 2K 일반 Fisher 33.80, 32K Fisher 38.86, DRRQR+복구학습 26.44. RULER 2K는 각각 40.75, 36.67, 38.90, 29.64이며 Dense는 47.10. A100 배치 256에서 Dense 대비 decode 2.03×."
  assumption: "학습 없이 head별 memory length로 유한 calibration window의 Fisher 누락분을 보정하고 head 내부 채널 순위는 유지한다."
  endpoint: "retrieval 및 RULER 점수, 채널 유지율 %, end-to-end decode 배율."
  open: "Table 1의 50% 유지 설정에서는 Corrected Fisher RULER 45.30이 2K 일반 Fisher 45.74보다 낮다. 장문 자유 생성과 공동 KV·state 실측 예산 결과는 미확인."
  contradicts: "arXiv:2602.04852의 균일 DRRQR에 대한 retrieval 반례. 원 논문의 perplexity 결과는 별도 조건."
- id: "arXiv:2612.02307"
  title: "Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual"
  date: "2026-12"
  result: "§3, Tables 2·4. Qwen3.5-2B 배치 8에서 INT8 Plane과 Spectral 모두 Dense FP32 대비 9.17× 상주 state 압축. Dense/Plane/Spectral RULER는 93.94/93.68/93.85, LongBench는 34.925/34.863/34.823. 4B 배치 1 Plane은 Dense 대비 7.21× 및 −0.04/−0.120점. 2B 배치 64 A100 그래프 재생은 2,141 vs 2,114 tok/s."
  assumption: "고정 가중치, 체크포인트별 FineWeb readout으로 보정한 공유 value basis, 요청별 적응형 residual. 공유 성분의 정확한 폐쇄성은 동일 recurrent 입력, 일치하는 초기화, 정확 산술 조건."
  endpoint: "4K RULER·LongBench 점수, Dense/state 저장량 배율, 128토큰 프롬프트에서 CUDA Graph decode tok/s."
  open: "§5.1. 대체 calibration 도메인과 긴 자유 생성은 미검증. 4B PACE-4는 Plane보다 RULER +0.14, LongBench +0.690점이며 시뮬레이터 기반 추정 state 저장량은 더 큼. 2B STEPQuant 비교는 RULER 130개. 배치 64에서 버퍼 포함 recurrent 메모리 상한은 5.72× 감소, 소배치 eager 전체 요청은 4.5–6.8% 느림."
  contradicts: "직접 모순 없음. 동일 저장량의 Spectral은 RULER에서 앞서고 LongBench에서는 Plane이 소폭 앞섰다. SPARE v1 고정 value PCA 비교에는 적응형 residual이 없다."
- id: "arXiv:2611.14246"
  title: "SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving"
  date: "2026-11"
  result: "§§5.1–5.6, Figures 8·11·12. 4B–120B 하이브리드 4종에서 Dense Mamba-SSM/FLA 대비 peak recurrent state 1.6–2.6× 감소, decode 평균 1.25×·최대 1.58×, 24개 모델·과제 조합에서 정확도 −1.6~+2.6점. Qwen3.5-9B MATH-500의 32K cap 도달은 11.4% vs Dense 16.0%."
  assumption: "prefill 종료 state의 요청별 SVD, decode 중 local SVD와 비동기 CPU consolidation. RTX PRO 6000 한 장, FP32 state. 소형 두 모델 BF16, 대형 두 모델 NVFP4 weights 및 FP8 KV."
  endpoint: "peak recurrent state 메모리 비율, decode 처리량 배율, 정확도 점수 및 cap 도달률 %."
  open: "§5.6에서 CPU consolidation 제거 시 Qwen 계열에 rank가 누적된다. Qwen 두 모델에서 consolidation 적용 state 메모리는 미적용의 0.62×/0.65×. Plane·SPARE와 동일 모델 및 동일 예산의 직접 비교는 미확인."
  contradicts: "직접 모순 없음. SPARE의 고정 subspace와 다른 조건에서 요청별 rank 변동 및 online 유지 효과를 측정했다."
- id: "arXiv:2611.07552"
  title: "SPARE: State-Aware Recurrent Memory Compression for Efficient Hybrid Language Models"
  date: "2026-11"
  result: "v2 Tables 1–3, Figure 5. OLMo Hybrid 7B에서 4× 압축 시 SPARE-H 61.55%, SPARE-U 60.02%, DRRQR 45.71%, Dense 60.10%의 6과제 평균. State PCA 61.55%, Input PCA 61.32%. v1 Figure 4(b)는 동일 rank와 12 MiB에서 보상 없이 Key PCA가 Value PCA·State PCA보다 높은 associative retrieval을 보고."
  assumption: "v2는 head별 고정 state-derived subspace와 이질적 rank를 사용하고 복구학습을 하지 않는다. v1 축 비교는 동일 calibration과 head별 rank를 사용한다."
  endpoint: "Contains Accuracy %, 요청당 상주 state MiB. v2 품질 생성은 최대 48토큰, A100 시스템 실험은 128토큰 prefix와 64 decode steps."
  open: "v2 §4.6에서 32K multi-key retrieval은 평균 rank 24/48에서 85.42%/94.79%, Dense 97.92%. §4.7의 2K–64K state energy 측정은 Dense associative-retrieval 궤적을 사용한다. v1 Figure 4(b)의 정확한 막대값은 미확인."
  contradicts: "arXiv:2602.04852의 DRRQR을 동일 4× 예산의 retrieval에서 앞섰다. 이 비교는 복구학습 없는 DRRQR이다."
- id: "arXiv:2611.01864"
  title: "Quantizing Recurrent Language Models Is Easier Than You Think"
  date: "2026-11"
  result: "LoReS §4 및 Appendix G Tables 21·23. Qwen3.5-9B AIME pass@1은 유효 8.0 bit에서 80.0%, 5.0 bit에서 25.0%, FP32 state 83.3%. AIME 65,536토큰 cap에서 nearest rounding 792/1,920건, stochastic rounding 275/1,920건, FP32 240/1,920건."
  assumption: "value-axis scale grouping, decay 기반 혼합 정밀도, stochastic rounding. §4.2 오차 상계는 모든 시점에서 decay가 1보다 작은 공통 상수로 제한된다는 조건."
  endpoint: "유효 bit/state value, pass@1 %, cap 도달 건수, token-level cross-entropy 증가량."
  open: "§4.3 및 Appendix G. Kimi의 value-axis nearest rounding은 응답 길이가 오히려 짧아졌다. cap 도달 증가만으로 이 조건의 정확도 저하를 설명할 수 없다."
  contradicts: "PACE Table 2와 선호 축이 달라 보이지만 모델, 비트, rounding 주기, 평가 지표가 다르다. LoReS Table 4에서도 축 우위는 모델과 비트에 따라 달라진다."
- id: "arXiv:2610.39931"
  title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows"
  date: "2026-10"
  result: "Tables 3·7. Qwen3.5-4B GGA@4+PW-S8은 5.784 bit/value에서 7과제 69.83%, 평균 29.07K 생성 토큰. GGA@5는 5.678 bit/value에서 67.23%, 32.27K. STEP@4+PW-S8은 5.790 bit/value에서 63.67%, 35.15K."
  assumption: "미래 예측 손실에 대한 writeback gradient로 head 폭을 배분하고, 최근 write는 별도 queue에서 유지한 뒤 historical state에 반영한다."
  endpoint: "코드·scale·FP16 pivot·queue를 포함한 bit/value, 7과제 정확도 macro %, 과제별 평균을 동일 가중한 생성 토큰 수."
  open: "§6. 반복 및 cap 종료가 남고 원인 분석이 미완료다. 논문은 주로 고정 window를 사용하며 PW 전용 효율 커널과 end-to-end 처리량 측정은 보고하지 않는다."
  contradicts: "arXiv:2609.38169의 STEP 방식보다 Qwen3.5-4B의 이 비교에서 높은 점수. STEPQuant 원 논문의 27B 또는 KDA 결과로 일반화할 수 없다."
- id: "arXiv:2610.29545"
  title: "PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States"
  date: "2026-10"
  result: "§§6–7, Table 2. Qwen3.5-4B에서 같은 5.28 resident bit/value로 key-axis group 32는 IFEval 80.59%, 32,768토큰 WikiText-103 perplexity 7.719. value-axis group 32는 73.75%, 8.158. Dense는 82.26%, 7.713."
  assumption: "4비트 기본 state, 8토큰마다 rounding, INT8 decode buffer. PACE-4/8은 오차를 오래 유지하는 head를 8비트로 보호한다."
  endpoint: "resident bit/value, IFEval strict prompt accuracy %, perplexity. GSM8K·MATH-500은 greedy 1,024토큰 cap."
  open: "§7.2의 mixed-buffer 설정은 Qwen3.5-4B에서 DAMP INT4 변형보다 낮다. Plane §5.1의 PACE-4 결과는 reference simulator와 추정 packed footprint를 사용한다."
  contradicts: "§7.2에서 동일 resident bits의 Q-Mamba DSQ 재구현보다 높았다. 비교용 DSQ에는 원 논문의 fine-tuning이 빠져 있다."
- id: "arXiv:2609.38169"
  title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization"
  date: "2026-09"
  result: "Tables 1·3, Appendix G. BF16 weights Qwen3.8-27B에서 STEP 6.36 bit/value는 80.59%, FP32 80.60%, DAMP 6.38 bit/value 변형은 33.93%. W4 AWQ weights에서 STEP nominal 6/4는 79.27%/78.98%, FP32 state 79.32%."
  assumption: "gate 기반 오차 지속성과 readout 민감도로 정밀도를 할당한다. DAMP 비교는 저자 재구현이며 6.38 bit 변형은 기본 INT8 부분을 INT4로 바꿨다."
  endpoint: "state bit/value, 7개 reasoning·code·instruction 과제의 평균 정확도 %."
  open: "Table 3에서 Kimi W4 AWQ nominal 4는 56.66%, FP32 state는 58.95%. Plane과의 직접 비교는 Plane Table 2의 Qwen3.5-2B 4K RULER 130개로 제한된다."
  contradicts: "동일 논문의 비교에서 DAMP 저비트 변형과 uniform INT8보다 높은 점수. 원래 DAMP 9.88 bit/value는 Qwen에서 80.88%."
- id: "arXiv:2609.38166"
  title: "LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization"
  date: "2026-09"
  result: "§§3–4, Table 1. 3모델×4과제 평균 FP32 84.0%, LeapQuant nominal 8/6/4 bit는 84.4%/84.4%/78.3%. INT8 window-boundary state는 보정 성분과 scales를 포함해 9.52 bit/value 상당이며 활성 요청의 window buffer가 추가된다."
  assumption: "window 경계에서만 재양자화하고, window 내부의 고정 저비트 state와 고정밀 write buffer를 함께 읽는다. Compensator Tokens가 큰 성분을 보존하고 나머지를 smoothing한다."
  endpoint: "3 seed 평균 accuracy %, nominal bit 및 부가 저장량 포함 boundary bit/value, vLLM decode 배율."
  open: "§4.2에서 nominal 4 bit의 GLM 및 Qwen3.8-Flash-Next BeyondAIME·LiveCodeBench 저하가 크다. Figure 8의 RTX PRO 6000 실험에서 이 두 모델은 8개 layer만 사용했다."
  contradicts: "Table 1의 같은 설정에서 6비트 TurboQuant 적용은 평균 60.1%, LeapQuant 84.4%. 결과의 범위는 recurrent-state 적용이다."
- id: "arXiv:2602.04852"
  title: "On State Reduction in Linear Attention"
  date: "2026-02"
  result: "v3 Table 1. GDN 1.3B에서 recovery fine-tuning 후 50% 제거 조건의 DRRQR은 WikiText-2/LAMBADA perplexity 16.3/12.0, zero-shot 58.0%. Dense는 16.8/9.7, 59.4%. 같은 조건의 gradient comparator는 16.4/10.5, 58.3%."
  assumption: "rank-revealing QR로 Q/K 구조적 채널을 선택해 기존 커널과 호환되도록 줄인다. 인용 수치는 recovery fine-tuning 이후."
  endpoint: "제거 채널 비율 %, perplexity, 평균 zero-shot accuracy %."
  open: "Table 1에서 WikiText-2가 개선되는 조건에서도 LAMBADA는 악화된다. SPARE 및 Corrected Fisher의 retrieval 비교는 이 perplexity 결과를 retrieval로 외삽할 근거가 부족함을 보여준다."
  contradicts: "직접 모순 없음. arXiv:2611.07552 및 arXiv:2612.12939의 retrieval 조건에서는 비교용 DRRQR이 더 크게 하락했다."
- id: "arXiv:2602.02195"
  title: "State Rank Dynamics in Linear Attention LLMs"
  date: "2026-02"
  result: "§5, Table 1. Qwen3-Next-Instruct에서 high-rank head 제거 시 GSM8K/NIAH 96.9%/90.6%, Dense 100.0%/93.8%. Low-rank head 제거 시 NIAH 46.9%. 논문은 JRNP에서 recurrent KV-state 저장량 38.9% 감소를 보고."
  assumption: "head별 유효 rank와 norm으로 학습 없이 head 제거 대상을 정한다."
  endpoint: "GSM8K 및 NIAH 정확도 %, 논문이 정의한 KV-state 저장 감소율 %."
  open: "§§5.4·8. Low-rank head 제거가 retrieval을 크게 악화시킨다. head 제거 결과를 head 내부 basis 압축이나 전체 serving peak memory로 옮긴 결과는 미확인."
  contradicts: "낮은 유효 rank를 head 제거 가능성으로 곧바로 해석하는 데 대한 반례. SPARE의 head 내부 투영과는 다른 개입."
```