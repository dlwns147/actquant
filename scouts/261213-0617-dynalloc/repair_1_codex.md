## K2

```gaps
gaps:
- title: "KV 증가에 맞춘 GDN value 방향별 정밀도 전환"
  root_question: >-
    고정 W4 Qwen3.5-4B의 16K MATH 생성에서, KV가 늘어날 때 GDN 상태를 방향별로
    압축하면 같은 실측 피크와 지연에서 최선의 기존 정책보다 정답률을 6%p 이상 높일 수 있는가?
  contribution: >-
    원래 배포 결정은 126 MiB/요청에서 방향별 전환을 구현할지, 전체 상태를 한 번 전환하거나
    실행 상태를 유지하고 KV를 점진 압축할지였다. 가장 직접적인 경쟁 정책은 KV3와 FP32
    상태를 유지하다가 물리 예산에 닿기 직전에 전체 상태를 한 번 FP8+SR로 바꾸는 것이다.
    이 정책의 오답 중 방향별 전환이 개입할 수 있는 문항이 충분해야 K2가 그 결정을 바꿀 수 있다.
  source_type: "bridge"
  source: >-
    E-0108(stage2/observations.md:2–3)은 8–16K MATH에서 K3S5 .66,
    KV4+FP32 .85를 보고했다. 이 관측이 없으면 장문 손상 구간을 고를 근거가 사라진다.
    PI의 E-0109 메모는 ZebraLogic에서 5·6비트 GGA+PW가 KV3+FP32보다
    11·12%p 낮았다고 보고한다. 이 관측은 상태 폭만 높이는 간단한 대안을 약화시키지만
    MATH에서 FP8+SR이 남기는 손상은 알려주지 않는다.
    Plane(arXiv:2612.02307 §3, 식 1–3)은 고정 value 투영이 GDN 전이와 교환됨을
    보였다. 이 결과가 방향별 전환 설계를 가능하게 한다.
    ReplaySSM(arXiv:2610.13778 §7.4)과 LoReS(arXiv:2611.01864 Appendix G, Table 20)는
    정적 확률적 반올림 상태를 실제 경쟁 정책으로 포함해야 할 근거다.
    E-0078(stage2/observations.md:85)은 progressive KV가 정적 KV2를 이길 수 있음을 보여
    연속 FP32 상태와 progressive KV를 결합한 대조군을 포함해야 할 근거다.
  first_pass: >-
    초기 잔차 투영의 목적은 KV3를 KV4로 높이는 것이었다. E-0108의 KV3·KV4 차이가
    +1.3%p [-2.2,+4.8]였으므로 그 교환을 보류했다. Stage 2의 방향별 전환은
    K1의 전체 상태 전환과 같은 배포 결정을 겨냥하며, 차이는 첫 전환 이후에 생긴다.
    독립 K2는 철회하고 이 차이가 충분히 큰지 판정하는 검사를 K1의 후속 비교 조건으로 남긴다.
  thesis: "G-31(b), D-089. K2는 K1에서 전환 이후의 상태 정밀도가 여전히 중요한 경우에만 검토할 비교군이다."
  hypothesis: >-
    S'=A_tS+β_t k_t v_tᵀ에서 고정 value 기저 U를 쓰면
    S'U=A_t(SU)+β_t k_t(v_tᵀU)다. 같은 recurrent 입력에서 한 방향의
    반올림 오차는 다른 방향의 다음 상태 갱신에 직접 섞이지 않는다.
    자유 생성에서는 readout과 이후 토큰에 영향이 전파될 수 있다.
    이 성질을 이용해 첫 전환 시점부터 필요한 방향만 FP8+SR로 내리면 일부 고정밀
    상태를 더 오래 살릴 수 있다. 원래의 6%p 예측을 지지하려면 먼저 전체 전환의
    오류 중 첫 정책 분기 이후에 발생한 회복 가능 사례가 충분해야 한다.
    두 번째 개입인 투영 잔차를 줄여 KV4를 확보하는 방식은 KV3→KV4의 확인된
    이득이 작고, E-0064의 동비용 EF 결과도 약해 우선순위가 낮다.
  rival: >-
    동일한 투영·정밀도·seed로 첫 정책 분기까지 진행한 뒤 전체 상태를 FP8+SR로
    전환하는 정책이 가장 싼 직접 대조군이다. 일반 좌표계의 전체 전환은 실제 배포
    대조군으로도 유지한다. 정적 K3+FP8/SR, 최선의 정적 KV×state, 연속 FP32와
    충실한 PM-KVQ의 조합, 정적 SR 상태와 progressive KV의 조합을 모두 남긴다.
    ReplaySSM·LoReS·LeapQuant·Plane도 해당 피크와 지연을 충족하면 적격이다.
    E-0108 정적 행과 E-0078 progressive 결과는 새 GPU 실행 없이 검토할 수 있다.
    E-0078은 PACE48을 썼으므로 연속 FP32+PM-KVQ의 대체 결과로 사용하지 않는다.
    공개 논문 행과 구현으로 재현 기준과 이식 경로를 확인할 수 있지만, 해당 예산의
    W4 4B 장문 정확도와 실측 피크를 비교하려면 각 정책의 새 실행이 필요하다.
    미이식 정책은 미확인으로 표시하고, 실제 피크·지연 초과가 확인된 경우에만
    해당 배포 조건에서 제외한다.
  estimand: >-
    최종 추정량은 전체 적격 문항에서 방향별 정책과 최선의 적격 기존 정책 간
    paired 정답률 차이다. 선행 추정량은 같은 산술을 쓰는 단일 전환 대조군에서
    첫 정책 분기에 도달했고 최종 오답인 문항의 비율이다. 이 비율은 방향별 정책의
    양의 개선폭에 대한 상한이다. 분기 전 답은 동일하고 단일 전환에서 이미 정답인
    문항은 양의 차이를 추가할 수 없다.
  poc: >-
    K1에 남길 가장 싼 검사는 방향별 커널을 만들기 전에 한 번의 대조군 실행으로
    상한을 구하는 것이다. 기존 문항 ID와 prompt 길이로 새 적격 명단을 먼저 잠근다.
    Qwen3.5-4B AWQ awqclipstd W4, 동일 seed·배치·sampling, KV3 g128,
    16,384 생성 한도와 finalize87을 사용한다. 단일 전환 대조군에 첫 부분 전환이
    필요해지는 토큰과 최종 정오답을 기록한다. 두 정책이 그 시점까지 같은 prefill,
    상태 업데이트, KV 페이지, RNG와 배치 실행 경로를 쓰는지 먼저 확인한다.
    투영 산술을 쓰는 대조군은 상한 계산용이며, 일반 좌표계 단일 전환은 배포
    비교에 남긴다. 공통 접두사가 검증되지 않으면 이 상한으로 판정하지 않는다.
    기존 E-0108 행에는 이 대조군의 문항별 궤적과 새 문항 명단이 없다.
    공개 행을 읽는 데 추가 GPU는 들지 않지만 상한을 얻으려면 대상 모델 실행이 필요하다.
  win_kill: >-
    n=600에서 분기 도달 오답이 36개 미만이면 그 표본의 +6%p는 완전 회복을 가정해도
    불가능하다. 모집단까지 종료하려면 그 비율의 단측 95% 정확 이항 상한이 6%보다
    낮아야 한다. 36개 이상은 가능성만 열어 둔다. 비교를 재개하려면 K1의 단일 전환이
    실제 배포 후보로 남고, 검증된 공통 접두사에서 충분한 회복 여지와 paired 정밀도가
    확보되며, 방향별 변환이 메모리와 지연 한도에 들어야 한다.
    반례로 같은 비용에서 방향별 전환 .76, 조기 압축 .71, 늦은 전체 전환 .72,
    연속 FP32+충실한 PM-KVQ .78, 정적 FP8+SR .77을 놓았다.
    조기 압축만 비교하면 이기지만 수정 비교는 전체 전환에 +4%p,
    최선의 기존 정책에 −2%p여서 정확도에서 탈락한다.
    더 싼 적격 정책이 정확도와 긴 입력 조건을 충족하고 6%p 실용 동률 범위에
    들면 그 정책을 택한다. 다른 설정까지 충족하는 제3의 정책도 같은 기준으로
    비교하며, 대상 조건에서도 우세하면 그 정책을 택한다.
    방향별 정책이 모든 적격 상대에 관측 +6%p 이상이고 paired 단측 95% 하한이
    0을 넘고 실측 피크·지연 및 긴 입력 기준까지 충족하면 이 조건에 배포한다.
    어떤 상대에 대해서든 단측 95% 상한이 +6%p 미만이면 이 방향별 정책을
    해당 조건에서 종료한다. 90% 구간이 ±6%p 안이면 실용적 동률로 보고
    더 싼 정책을 택한다. 경계를 가로지르고 어느 판정도 충족하지 못하면
    불확정으로 남긴다. 동일 비용에서 모든 상대를 이겨도 기저 순서의
    인과 효과까지 주장하지 않는다.
  arithmetic: >-
    계획값은 K3 g128 6.5 KiB/토큰, FP32 상태 48 MiB, 공유 기저 B16 기준
    1 MiB/요청이다. 6.5 KiB에는 g128당 4 bytes의 scale·zero를 가정했다.
    BF16 꼬리, allocator 페이지, 변환 임시 버퍼와 피크가 생기는 시점을 실측하기
    전까지 첫 분기는 약 11.6–11.8K 전체 토큰의 추정치다.
    Claude의 약 2.9%p는 추정 도달률 .15에 다른 비교의 8–16K 격차 .19를
    곱한 값이다. FP8+SR, 전환 이후 문항과 실제 배치의 회복 상한은 제공하지 않는다.
    n=600, paired discordance .30이면 95% 반폭은 약 4.4%p다.
    두 값 모두 계획치이며 적격 n과 discordance 실측치는 없다.
    대조군 한 개의 최대 생성량은 9.83M 토큰이다. 기존 엔진 가정 3,500 tok/s에서
    약 0.78 GPU-h이고, 4시간에 생성만 마치려면 약 683 tok/s가 필요하다.
    해당 투영 경로의 처리량과 구현·컴파일·prefill 비용은 미측정이다.
    64 GPU-h 한도를 초과했다는 근거는 없다.
```

```repair
repair:
- id: "K2"
  answers:
  - "Codex의 도달 가능 오답 수 미확인 → 같은 접두사에서 단일 전환 1회로 상한을 구한다. 표본상 불가능과 모집단 판정을 구분한다."
  - "Codex의 적격 문항·검출력·비용 미확인 → 사용 이력으로 문항을 잠그고 실제 n·discordance·처리량으로 판정 가능성을 계산한다. 기존 엔진 수치는 계획치다."
  - "Claude의 K1 세분화 objection → 독립 K2를 철회한다. K1에서 늦은 전체 전환 후에도 회복 여지가 확인될 때만 비교군으로 복귀한다."
  - "Claude의 2.9%p 상한 주장 → 교차 설정에서 나온 .19 대신 같은 산술·문항·예산의 단일 전환 도달 오답 비율로 상한을 측정한다."
  - "K1에 제기된 약한 비교군과 물리 바이트 문제 → 충실한 progressive KV+FP32, 정적 SR 및 progressive KV+SR을 유지하고 packed 피크에 변환 workspace까지 포함한다."
  - "PI의 E-0109 → 5→6비트 GGA+PW는 ZebraLogic 손상을 줄이지 못했다. K2의 MATH 개선량이나 정적 FP8+SR의 열세로 환산하지 않는다."
  changed: "방향별 커널을 구현하기 전에 단일 전환 결과만으로 원래 6%p 판정의 가능성을 검사한다. 원래 배포 질문과 효과 기준을 유지한다."
  dropped: "독립 K2는 K1의 늦은 전체 전환을 세분화한다. 현재 기록에는 추가로 회복할 수 있는 오류의 분율이 없다. 가장 강한 잔여 대안은 K1의 동비용 전체 전환이며, 도달 오답률의 단측 상한이 6% 미만이면 방향별 정책을 배제할 수 있다. 충분한 회복 여지와 실측 비용 적격성이 확인되면 K1의 비교군으로만 복귀한다."
```

```searches
searches:
- query: "after:2026-12-10 Gated DeltaNet cache kernel fold value basis depthwise convolution SiLU rotated output gated RMSNorm split FP32 FP8 state conversion prefix equivalence Qwen3.5"
  where: "웹 검색, NVIDIA 문서, arXiv"
  hits: ["NVIDIA cuDNN Fused GDN Decode / Verify Steps as a FlashInfer Backend", "arXiv:2612.14177 Flash-GDN2 (Part 1): Fast and Spectrally Bounded Gated DeltaNet-2 on Blackwell"]
  open: "공개 커널은 변환과 실제 실행 경로를 점검할 근거를 제공한다. Qwen3.5-4B H200/A100에서 공통 접두사를 유지하는 방향별 전환의 처리량과 workspace는 확인되지 않았다."
refs:
- {id: "nvidia:cudnn-flashinfer-fused-gdn", title: "Fused GDN Decode / Verify Steps as a FlashInfer Backend", url: "https://docs.nvidia.com/cudnn/latest/operations/LinearAttention/gdn_decode_flashinfer_backend", checked: "2026-12-13"}
- {id: "arXiv:2612.14177", title: "Flash-GDN2 (Part 1): Fast and Spectrally Bounded Gated DeltaNet-2 on Blackwell", url: "https://arxiv.org/abs/2612.14177", checked: "2026-12-13"}
papers:
- {id: "arXiv:2612.14177", title: "Flash-GDN2 (Part 1): Fast and Spectrally Bounded Gated DeltaNet-2 on Blackwell", date: "2026-12", result: "저자 보고 B200 GDN-2 단일 토큰 decode에서 cuDNN FROST 대비 4.2–6.1배이며 FP8 state pooling을 포함한다.", assumption: "GDN-2와 Blackwell 전용 커널의 조건이다.", endpoint: "B200 커널 성능 및 별도 1.45B GDN-2 체크포인트 실험.", open: "W4 Qwen3.5-4B의 혼합 방향 전환과 H200/A100 처리량.", contradicts: ""}
```

공개 구현의 성능 수치는 다른 하드웨어와 실행 경로에서 나왔다. 따라서 이를 K2의 처리량이나 4시간 내 완료 가능성을 검증하는 데 사용하지 않았다. [NVIDIA fused GDN 문서](https://docs.nvidia.com/cudnn/latest/operations/LinearAttention/gdn_decode_flashinfer_backend) · [Flash-GDN2](https://arxiv.org/abs/2612.14177)