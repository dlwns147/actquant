## K1

**dropped: 상태 이식 시험을 독립적인 방법 선택 기준에서 제외한다.** 원래 결정은 144.83 MB에서 생성 KV를 줄여 FP32 순환 상태를 보호할지, 상태를 압축해 더 많은 KV를 보존할지였다. 강한 경쟁 설명은 순환 상태가 중간값을 저장하지 않아도 조회와 종료를 개선할 수 있다는 것이다. E-0111에서는 이미 FP32 상태를 유지하는 PK가 가장 강한 실측 팔이었다. 따라서 중간값 이식의 양성·음성 어느 쪽도 실제 퇴출 방식과 PK의 비교를 대신할 수 없다.

이식 시험 자체는 수리할 수 있다. 같은 출처 상태에 스냅샷 이후 공개한 서로 다른 연산 두 개를 적용하고, 후보를 모델에 보여 주지 않은 채 **전체 자유 출력에서 두 결과가 모두 정확히 일치하는 비율**을 판정한다. 홀짝이나 범위만 아는 모델이 구별하지 못하는 값들을 같은 속성 안에서 균등하게 배치하고, 정답이 출처 값의 복사나 미리 계산된 답과 다른 문항만 쓴다. 게이트의 반례처럼 두 후보의 전체 확률이 0.001이고 상대 선호만 움직이면 기존 지표는 +10%p가 될 수 있어도 새 판정은 통과하지 못한다. 이 수리는 계산 경로를 검증하지만 배포 팔을 선택하지 않는다. 기존 이력 재생 비용 12–30 GPU-h는 H200 600토큰/s 가정의 투영치다. 수정된 일치율의 대응 분산도 미측정이다. **직접 비교에서 퇴출 방식이 이기고, 값 전달 여부에 따라 실제로 보존할 페이지가 달라지는 후속 정책이 생길 때** 이식 시험을 보조 분석으로 되살린다.

**새 질문 · K2 수정판**

- **title** — FP32 상태를 유지할 때 생성 KV 퇴출이 점진적 양자화를 이기는가
- **root_question** — 144.83 MB에서 FP32 순환 상태를 유지하는 고정 W4 하이브리드 디코더는 생성 이력의 일부를 R-KV로 퇴출하고 남은 KV에 더 많은 비트를 써서, PK와 가장 강한 적격 대조군보다 장출력 정답률을 최소 5%p 높일 수 있는가?
- **contribution** — 같은 실측 피크와 지연 한도에서 이 비교를 이긴 방식으로 생성 이력 관리 정책을 바꾼다. 이 질문의 결정은 **FP32 상태에서 어떤 KV 방식을 쓸지**다. 상태 정밀도 자체의 최적점은 별도 결정이다.
- **source_type** — bridge
- **source** — O-new-1~3(관측 2–4행)은 PK의 73.6% 정답률, 23.6% 상한 도달률과 기존 정책 전환의 작은 여유를 보여 준다. 이를 빼면 비교 예산과 실측 손실 근거가 사라진다. E-0100과 E-0111은 FP32를 고정할 근거를 준다. 하이브리드 frontier 2행과 장출력 KV frontier 5행에 맞선다. R-KV §3을 빼면 중복 생성 토큰을 먼저 버리는 실행 방식이 사라진다. BreadthKV §4를 빼면 반대 방향인 저정밀 다수 보존의 직접 대조가 약해진다.
- **first_pass** — K1의 이식은 주 판정에서 제외했다. 입력 프롬프트와 최신 생성 구간을 보호하고, 이후 생성 이력에서 R-KV의 공개 선택 규칙으로 물리 페이지를 회수한다. BF16·KV4·KV3은 같은 피크에서 서로 다른 보존 폭을 시험하는 공개 방식의 작동점이다. 새로운 퇴출 알고리즘이라는 주장은 하지 않는다.
- **thesis** — D-092의 고정 예산에서, 활성 상태를 보호한 채 증가하는 KV를 관리하는 방식의 선택.
- **hypothesis** — 오래된 생성 이력의 일부가 중복이라면 그 공간을 회수해 남은 KV의 정밀도를 높여도 필요한 풀이 정보가 유지된다. 반대로 재진술되지 않은 풀이 단계가 중요하면 더 많은 위치를 저정밀로 유지하는 PK·BreadthKV·SealKV가 이길 수 있다. 중간값 전달 여부는 WIN에 포함하지 않는다.
- **rival** — **PK가 현재 확인된 최강 팔**이다. 같은 모델·예산·평가에 해당하는 보관 출력은 그대로 재사용하고, 새 평가 세트나 실행 경로가 달라진 부분만 다시 돌린다. 정적 KV×상태 및 PM-KVQ도 같은 조건에서 적격이면 유지한다. 공개 R-KV 포트와 프롬프트 보호 Random Attention은 빌드·호환성·실측 비교 비용을 각각 부담한다. BreadthKV와 RoCoKV의 공개 논문 행은 비교군을 지명하는 데 쓸 수 있지만 같은 하이브리드 판정값으로 재사용할 수 없다. 실행 가능한 공개 구현은 확인하지 못했으므로 재현에는 구현과 논문 행 검증 비용을 별도로 잡는다. **SealKV의 공개 코드가 실제로 있다.** 배포 플러그인은 vLLM 0.16.0, 헤드 차원 128로 제한되며 Qwen3.5-4B는 256이다. 공개 플러그인 그대로는 적격이 아니다. 공개 참조 코덱을 256차원에서 검증할 수 있으면 정확도 대조에 쓰고, 패킹 포트가 피크·지연을 충족하면 서빙 대조에도 넣는다. 이식이나 재구현 미완료는 해당 방식의 패배로 기록하지 않는다. [R-KV 공개 포트](https://github.com/Zefan-Cai/R-KV), [Random Attention 공개 구현](https://github.com/SalesforceAIResearch/Random-Attention), [SealKV 지원 조건](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/main/sealkv_vllm/README.md)
- **estimand** — 같은 문항과 시드에서 16,384토큰 이내 자연 종료 및 정답 여부를 쌍으로 비교한다. 상한 도달은 0점이다. 장입력 정확도, 피크 바이트, FLOPs, 처리량과 지연은 별도 채택 조건이다.
- **poc** — 먼저 같은 H200에서 한 문항으로 공개 BF16 R-KV 포트와 PK의 코덱 일치, 실제 페이지 반환, 퇴출 순간 피크를 확인한다. KV4·KV3은 살아남은 코드·스케일·원래 위치를 보존하여 재양자화 오차를 섞지 않는다. 물리 회수가 안 되거나 공통 피크를 넘으면 해당 포트는 타당성 실패다. 적격한 팔은 공개 레시피의 가장 가까운 행을 재현한 뒤, 별도 개발 문항에서 선택을 잠그고 새 MATH 640쌍으로 비교한다. ZebraLogic과 장입력 HELMET/RULER-hard는 각 입력 길이에서 사전에 정한 공통 예산으로 검사한다. 이미 양쪽이 통과한 동일 조건의 장입력 경로는 재사용한다. 모든 비교에서 보정·빌드 비용과 온라인 선택·인덱스·압축 비용을 해당 팔에 귀속한다.
- **win_kill** — 새 방식이 PK를 6%p 앞서도 Random Attention이나 적격 SealKV가 같은 피크에서 7%p 앞서거나, R-KV의 작업 공간 때문에 피크가 초과되면 R-KV의 WIN은 실패한다. 반대로 단순히 반복이 줄어 이겨도 결과는 유효하다. **WIN**은 모든 적격 대조군 대비 정답률 차이의 동시 95% 하한이 +5%p를 넘고, 장입력 비열등 및 사전 고정한 처리량·지연 한도를 통과하는 경우다. 두 종류의 부하에서 모두 통과한 제3의 방식이 있으면 그 방식을 함께 판정한다. **실용적 동률**은 차이의 구간 전체가 ±5%p 안에 드는 경우다. 동률이면 실제 비용이 더 낮은 적격 방식을 채택하고 비용도 비슷하면 PK를 유지한다. **KILL**은 모든 적격 R-KV 작동점의 상한이 최강 대조군 대비 +5%p 미만일 때 이 예산에서 해당 교체를 접는 것이다. 구간이 경계를 가로지르거나 유력 대조군의 호환성이 미결이면 최강이라는 결론을 보류한다.
- **arithmetic** — FP32 GDN 행렬 50.33 MB를 빼면 94.50 MB가 남는다. 메타데이터와 작업 공간을 빼기 전 BF16·KV4·KV3의 상한은 각각 약 2,883·11,535·15,380 KV 토큰이다. 이 차이가 동비용에서 두 방식이 실제로 내리는 다른 결정이다. 640쌍에서 정오답 불일치율이 0.20이면 단일 대비 95% 반폭은 약 3.5%p다. 다중 대비와 실제 불일치율을 반영해 개발 세트에서 표본 수를 고정한다. 예를 들어 8팔×640문항×평균 12K 출력은 6,144만 출력 토큰이다. 실효 2,000토큰/s/GPU라면 생성만 약 8.5 GPU-h다. 이 처리량과 게이트의 6–9 GPU-h는 모두 **투영치**다. 가장 싼 다음 단계는 공개 포트의 1문항 피크·동등성 검사이며, 그 결과가 나오기 전에는 전체 비교가 비용 한도에 든다고 판정하지 않는다.

```repair
repair:
- id: "K1"
  answers:
  - "Codex · 부분 속성과 상대 로짓으로 WIN 가능 → 이식 보조 분석은 같은 출처에 후발 연산 두 개를 적용하고 전체 자유 출력의 정확 일치를 판정한다."
  - "Codex · 새 점수의 정밀도와 비용 미검증 → 기존 반폭을 재사용하지 않는다. 이식을 되살릴 때 개발 쌍에서 완전 일치율의 대응 분산과 전 군 비용을 먼저 잰다."
  - "Claude · 이식 양쪽 결과가 같은 서빙 대결로 이어짐 → 이식은 독립 후보에서 제외한다. 새 K2 질문은 PK와 적격 대조군을 상대로 자유 생성 정답률과 실측 비용으로 배포 방식을 직접 고른다."
  changed: "K1은 폐기. K2 수정판은 새 질문으로 평가한다. 공개 SealKV 플러그인의 128차원 제한과 공개 참조 코덱의 재사용 가능성을 구분했다."
  dropped: "K1을 이식 시험으로 수리해도 결과가 최초 배포 결정을 바꾸지 않는다. 가장 강한 대안은 직접 동비용 비교이며, 이식은 그 비교 이후 보존 정책을 달리할 근거가 필요할 때만 되살린다."
```

```searches
searches:
- query: "R-KV Redundancy-aware KV Cache Compression for Reasoning Models arXiv 2505.24133 released Github decode fixed memory peak Qwen3.5"
  where: "arXiv, OpenReview, GitHub"
  hits: ["arXiv:2505.24133 R-KV", "Zefan-Cai/R-KV 공개 vLLM·SGLang 포트"]
  open: "vLLM 0.25.1 포트의 실제 페이지 반환은 문서화됐다. Qwen3.5-4B의 저비트 패킹과 144.83 MB 피크는 확인하지 못했다."
- query: "RoCoKV official code 2611.25433 GitHub BreadthKV 2610.05685 code Random Attention 2609.03430 production github SealKV github released"
  where: "arXiv, GitHub"
  hits: ["SalesforceAIResearch/Random-Attention", "Dao-AILab/sealkv-kv-quant-inference", "arXiv:2611.25433 RoCoKV"]
  open: "Random Attention과 SealKV 공개 코드를 확인했다. RoCoKV와 BreadthKV의 실행 가능한 공개 아티팩트, SealKV 256차원 포트, 같은 조건의 강한 대조군 실측 행은 확인하지 못했다."
refs:
- {id: "arXiv:2505.24133", title: "R-KV: Redundancy-aware KV Cache Compression for Reasoning Models", url: "https://arxiv.org/abs/2505.24133", checked: "2026-12-13"}
- {id: "GitHub:Zefan-Cai/R-KV", title: "R-KV", url: "https://github.com/Zefan-Cai/R-KV", checked: "2026-12-13"}
- {id: "GitHub:Dao-AILab/sealkv-kv-quant-inference", title: "sealkv_vllm: the vLLM plugin", url: "https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/main/sealkv_vllm/README.md", checked: "2026-12-13"}
- {id: "GitHub:SalesforceAIResearch/Random-Attention", title: "Random Attention", url: "https://github.com/SalesforceAIResearch/Random-Attention", checked: "2026-12-13"}
papers:
- {id: "arXiv:2505.24133", title: "R-KV: Redundancy-aware KV Cache Compression for Reasoning Models", date: "2026-01 (v4)", result: "R1-Distill 모델의 보고 조건에서 KV 16% 또는 33%를 보존해 FullKV 정확도의 105%에 도달했다.", assumption: "주의 중요도와 키 중복에 근거한 선택으로 생성 KV의 상당 부분을 버릴 수 있다.", endpoint: "DeepSeek-R1 증류 모델의 추론 정확도, KV 예산, 처리량.", open: "고정 W4 GDN 하이브리드에서 FP32 상태와 함께 실제 피크를 맞춘 PK·저비트 보존 비교.", contradicts: ""}
```