```gaps
gaps:
- title: "저비트 KV 조회를 끝낸 뒤에도 반복 상태가 장추론 실패를 전달하는가"
  root_question: "144.83 MB에서 쓰는 저비트 KV 조회가 FP32로 갱신하는 Gated DeltaNet 상태에 오차를 남겨, 이후 KV를 동일하게 복원해도 긴 MATH 추론의 자연 종료 정답률을 10%p 이상 떨어뜨리는가?"
  contribution: "같은 토큰 이력에서 KV 조회 정밀도만 바꿔 얻은 FP32 반복 상태를 교환하면, 이후 캐시가 동일해도 정답 종료율이 달라진다. 이 결과가 나오면 하이브리드 코덱 설계자는 활성 상태의 저장 정밀도와 함께 반복 상태에 쓰일 어텐션 출력을 보존해야 한다."
  source_type: "bridge"
  source: "하이브리드 frontier 1행. arXiv:2611.38968 §4.2는 저비트 KV를 읽은 어텐션 출력이 후속 GDN에 들어가는 경로를 명시하고, §6.6·§8은 상태 우선 보호의 근거를 제시한다. 이 논문을 빼면 개입할 경로와 가장 강한 경쟁 설명이 사라진다. E-0111 O-new-1·2는 시험한 코덱의 문항별·길이별 교체가 PK 대비 이득을 내지 못했고, O-new-3은 144.83 MB의 PK가 선별된 1,086문항에서 73.6%, 비예산 A0가 96.3%, PK 상한 도달률이 23.6%였다고 보고한다. 이 관측을 빼면 배분 스케줄을 보류할 근거와 개입할 예산 조건이 사라진다. E-0069·E-0070은 상태 오차가 이후 KV에 남는 역방향을 확인했고, E-0082에서는 GGA의 실제 정밀도로 바꾸면 그 잔류가 거의 사라졌다. 이 세 관측을 빼면 반대 방향과 구별하기 위해 이식 시점에 KV 전체를 공통으로 맞추고, 과도한 인공 노이즈 대신 실제 저비트 조회를 써야 하는 이유가 약해진다."
  first_pass: "1단계의 KV→상태 가설을 유지했다. 당시 한 가지 복원 KV에서 상태를 이식한 뒤 곧바로 배분 우위까지 판단하려 했다. E-0111의 교체 상한과 E-0100의 상태 압축 손실을 반영해 배분 우위 주장을 보류했다. 두 종류의 후속 KV에서 상태 출처를 교차해, 한 특정 캐시와의 정합성만 좋아진 경우를 걸러낸다."
  thesis: "D1의 고정 예산 KV·상태 공동 최적화. 가장 큰 손실을 기존 코덱의 사용 시점으로 줄이기 어려운 조건에서, 공동 표현이 보존해야 할 경로를 판정한다."
  hypothesis: "저비트 KV로 바뀐 어텐션 출력은 뒤쪽 GDN이 쓰는 키·값과 게이트를 바꾼다. 상태를 FP32에 저장해도 이미 기록된 차이는 남는다. 8,192토큰까지 추론 중이던 같은 문항에서, 직전 1,024토큰 동안 BF16 KV를 읽은 상태는 PK 정밀도의 KV를 읽은 상태보다 이후 PK KV와 BF16 KV 각각에서 자연 종료 정답률이 최소 10%p 높을 것으로 예측한다."
  rival: "HybridQuant의 상태 우선 설명과 관측에 맞는 가장 강한 대안은 활성 상태의 반복 반올림과 현재 저비트 KV의 직접 조회 손실이다. 이 대안에서는 FP32 갱신과 동일한 토큰 이력이 주어지고 이후 KV도 같으면 상태 출처의 효과는 작다. 구체적 반례로, BF16 후속 KV에서는 BF16 조회 상태가 +14%p [6,22]를 내지만 PK 후속 KV에서는 같은 상태가 −3%p [−11,5]를 낼 수 있다. 첫 비교만 본 1단계 판정은 통과한다. 수정한 판정은 PK 조건에서 점추정치가 +10%p 미만이고 신뢰구간 하한도 0 이하라 실패하며, 상한 +5%p는 이 조건의 최소 유용 효과를 배제한다. 같은 상태를 다시 넣는 대조는 이 반례에서도 통과할 수 있으므로, 두 KV 조건에서 효과가 재현되어야 한다."
  estimand: "각 후속 KV 조건에서 BF16 조회 이력 상태와 PK 조회 이력 상태의 문항별 정답 종료율 차이를 구하고, 두 차이 중 작은 값 Δ를 추정한다."
  poc: "고정 W4 Qwen3.5-4B와 동일 샘플러를 쓴다. 과거 결과나 정답을 보고 고르지 않은 새 MATH 문항을 잠근 순서대로 선별하고, 변경 없는 PK 실행이 출력 8,192토큰에서 아직 추론 중인 첫 256문항을 사용한다. 문항당 시드 하나가 독립 단위다. 같은 PK 생성 토큰을 7,168토큰까지 재생해 공통 FP32 상태를 만들고, 직전 1,024토큰은 두 분기가 동일 토큰과 동일 출처의 새 KV 행을 받도록 한다. 이 구간에서 KV 읽기만 BF16과 PK의 실제 정밀도 정책으로 나눈다. 8,192에서 두 분기의 KV와 합성곱 캐시를 버리고 후속 KV 형식별 공통 스냅숏과 공통 합성곱 캐시를 넣는다. 출처가 다른 FP32 GDN 행렬만 교환해 네 팔을 만들고, 고정 토큰 재생 한 스텝 뒤 같은 난수 스트림으로 원래 16,384 상한까지 자연 생성한다. finalize87로 채점하고 상한 도달은 0점으로 처리한다. 출력 토큰 수·종료 유형·공통 토큰에서의 정답 및 종료 로짓을 보조 기록한다. 가장 싼 대조는 동일 상태 재삽입과 이미 같은 KV를 읽는 두 재생의 일치 확인이다. 한 문항 점검 뒤 별도 개발 8문항에서 PK KV 정책의 재현, 공통 캐시·위치의 일치, 실제 보유 바이트, 처리량을 확인한다. 256개 새 적격 문항과 처리량을 확보하면 같은 GPU 종류 8장으로 약 31 GPU-h, 4시간 이내다. 하나라도 충족하지 못하면 실행 가능성 결과로 기록한다."
  win_kill: "WIN은 두 조건 각각 점추정치가 +10%p 이상이고 동시 95% 하한이 0을 넘으며 동일 상태 대조가 허용 오차 안에 드는 경우다. 이때 다음 공동 코덱 비교는 활성 상태를 압축하기 전에, 반복층에 쓰이는 KV 조회 오차를 줄이는 표현을 우선 시험한다. KILL은 대조가 통과하고 어느 한 조건의 동시 95% 상한이 +10%p 미만인 경우다. PK 후속 KV에서 KILL이면 이 예산·모델·조회 구간에서 해당 경로를 우선 투자 대상으로 삼지 않는다. BF16 조건만 KILL이면 효과를 후속 KV에 의존하는 경계로 남긴다. 그 밖의 구간은 미결이다. 동일 상태 삽입만으로 결과가 달라지면 스냅숏·커널 문제부터 해결하고 판정을 보류한다. 10%p는 새 문항에서 코덱 개발 우선순위를 바꿀 최소 효과로 정했다. 2%p의 배분 우위는 이 표본이나 진단으로 판정할 수 없다."
  arithmetic: "FP32 GDN 행렬은 24×32×128×128×4=50,331,648 B(48 MiB), BF16 KV는 토큰당 32,768 B로 8,192개 문맥 위치에서 256 MiB다. 실제 문맥에는 프롬프트 위치도 더한다. 각 후속 KV 조건 안에서 두 팔은 같은 32비트 상태, 같은 KV와 합성곱 버퍼, 같은 토큰당 연산을 사용한다. 144.83 MB는 PK의 기록상 예산이며, BF16 참조 사본과 이식 버퍼를 쓰는 진단의 실측 피크는 별도로 잰다. 256문항에서 팔별 정답 불일치율이 30%라면 두 대비의 동시 95% 반폭은 약 7.7%p, 50%라면 약 9.9%p다. 불일치율은 계획 가정이다. E-0111의 1.4–1.7%p 반폭은 기존 팔 간 비교이므로 전용하지 않는다. 문항별 접두사 생성·재생 3회와 최대 8,192토큰 후속 생성 4회는 합계 약 1,468만 토큰 상당이다. 프롬프트·스냅숏까지 포함한 실효 처리량이 GPU당 150토큰/s 이상이면 27.2 GPU-h에 점검용 4 GPU-h를 더해 약 3.9시간이다."
leads:
- "실제 배분 경쟁은 보류한다. E-0100에서는 상태를 압축해 KV에 바이트를 주는 교환이 불리했고, E-0111에서는 기존 정책을 골라 쓰는 상한도 낮았다. 이식 효과가 확인돼도 새 표현을 실측 144.83 MB에서 가장 강한 PK·공개 레시피와 별도로 비교해야 한다."
```

```searches
searches:
- query: 'Qwen hybrid attention "KV" "state" "swap" KV read corruption recurrent state FP32 decode pulse causal Gated DeltaNet after:2026-12-09 before:2026-12-14 arxiv'
  where: "웹 검색 후 arXiv 원문"
  hits: ["arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", "arXiv:2609.04434 What Attention Recalls and Recurrence Controls in Hybrid Language Models"]
  open: "공동 양자화 논문은 경로를 명시한다. 상태 이식 논문은 서로 다른 입력의 프리필 캐시를 교차했다. 같은 긴 생성 이력에서 조회 정밀도만 바꾸고 후속 KV 두 조건을 교차한 판정은 확인하지 못했다."
- query: 'after:2026-12-09 before:2026-12-14 Gated DeltaNet attention KV error causal state swap recurrent state same prefix quantization long reasoning'
  where: "웹 검색 후 arXiv 원문"
  hits: ["arXiv:2612.08134 Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache"]
  open: "시각 입력 직후 캐시를 한 차례 개입한 논문이다. 장추론 중 저비트 조회를 끝내고 이후 캐시를 공통으로 맞춘 실험은 찾지 못했다."
refs:
- {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968v1", checked: "2026-12-13"}
- {id: "arXiv:2609.04434", title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models", url: "https://arxiv.org/html/2609.04434v1", checked: "2026-12-13"}
- {id: "arXiv:2612.08134", title: "Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache", url: "https://arxiv.org/abs/2612.08134", checked: "2026-12-13"}
papers: []
```

E-0111 수치와 역방향 개입 결과는 제공된 관측 요약을 근거로 삼았다. 원시 로그, PK의 위치별 정밀도와 실측 피크, 새 적격 문항 수, 이식 경로의 처리량은 확인하지 못했다. A0의 96.3%는 선별된 기록의 수치로, 새 문항의 예상 정답률이나 검정력 계산에 사용하지 않았다.