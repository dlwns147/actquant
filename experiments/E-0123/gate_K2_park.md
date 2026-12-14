- id: K2
  verdict: PARK
  class: strong
  pattern: ""
  parent: ""
  missing: "두 상한에서 토큰 ID 기반 512토큰 재구성이 실제 패킹 환경의 서비스 비용 조건을 충족하는지 확인해야 한다. 한 요청으로 전환을 점검한 뒤 최대 64개 비판정 요청에서 중첩 최고 바이트, 전환 시 토큰 간 지연, 동일 부하의 6,000 tok/s를 함께 측정한다. 기존 상태 경로는 CHARTER 기준 3.5–3.8K이며 새 구현의 측정값은 없다. 두 상한 통과 시 적격 비교군과 문항별 불일치율로 64 GPU-h 내 판정 규모를 확정한다. 실패 시 현 재구성 구현의 배포 시험을 중단하고 정확도 결론은 유보한다."
  searched: "2026-12-14 기존 검색 재사용 — arxiv Gated DeltaNet replay recurrent state quantization checkpoint precision suffix ReplaySSM delayed write PACE dynamic KV December 2026 after:2026-12-09 / Gated DeltaNet suffix reconstruction quantized KV mid decode state refresh after:2026-12-13. 수정 추가 검색 — PM-KVQ Gated DeltaNet mixed recurrent state hybrid port Qwen3.5 quantization 2026. PM-KVQ v2 §3, Appendix C.7 및 공식 구현 확인. 기존 HISTORY, experiments/index, claims_index, graveyard, outcomes, literature 검색 결과 재사용."
  nearest: "arXiv:2608.30310v2 §3 식 2 및 Table 1 https://arxiv.org/html/2608.30310v2 ; arXiv:2610.13778 Algorithm 4 및 GDN 부록 식 8 https://arxiv.org/html/2610.13778v1 ; arXiv:2505.18610v2 §§3.1–3.4, C.7 https://arxiv.org/html/2505.18610v2 ; https://github.com/thu-nics/PM-KVQ ; E-0111 kill(미검토), E-0118 p5 미검토 탐색, E-0121 p1 진행 중."
  shown: "Tail-Replay는 저장한 원래 attention 출력 은닉값과 정확한 KV로 4B의 5% 재생에서 LongBench 98.9%, RULER 99.9%의 상대 성능을 유지했다. ReplaySSM은 고정밀 체크포인트와 원래 입력을 보유한다. PM-KVQ는 70B AIME-2024의 2비트 목표에서 64.79%, KIVI 51.88%였다. E-0111의 단순 전환은 PK 대비 +0.4%p [−2.0,+2.8]였다. E-0118의 지속 배분은 112MB S20 73.9%, 160MB S30 83.1%였다. 이 결과들은 압축 KV와 토큰으로 활성 상태를 재구성하는 이번 비교를 결정하지 않는다."
  open: "112MB와 160MB 모두에서 일시적 메모리를 사용한 활성 상태 재구성이 최고 메모리와 서비스 비용을 지키면서 최선의 지속 배분을 3%p 넘게 이기는가."
  reason: "이전의 'PM-KVQ의 블록별 KV 배분과 상한별 최선의 고정 KV×상태 조합은 빠져 있다'는 반론은 'Full PM-KVQ ... separately full PM-KVQ with the best cap-sized mixed state'와 'The best static KIVI g128 KV × state pair'로 해소됐다. 이전 반례인 재구성 80/89%, PM-KVQ 혼합 상태 81/90%는 모든 비교의 동시 하한을 요구하는 새 WIN에서 탈락한다. 초기 상태 및 합성곱 이력, 압축 KV의 인과적 읽기, 재생 실패 요청 처리도 고정됐다. [still open, 단독 차단] 실제 전환 최고 비용과 처리량은 미측정이다. 나머지 산정은 불일치율 20% 가정에서 2,000문항 반폭 2.91%p, 2,710문항 반폭 2.5%p, 8개 방법의 적격 처리량 기준 각각 24.3/32.9 GPU-h다. 독립 문항 수와 실측 불일치율은 missing in packet이다. 현재 기록은 이 한도가 달성 불가능함을 보이지 않는다."
  contribution: "성공하면 하이브리드 서빙에서 KV 압축으로 확보한 메모리를 활성 상태의 일회성 복원에 사용하는 방법을 채택할 수 있다. 유효한 실패는 Qwen3.5-4B W4의 해당 두 상한에서 지속 배분을 대체하는 512토큰 재구성 방식을 퇴출한다."
  repair: "기존에 제안한 패킹 전환 측정으로 적격성을 확인하고, 발표 방법의 충실한 구현과 독립 문항 수, 비교군별 불일치율 및 전체 비용을 확인한 뒤 판정한다."
  accept_if: ""
  design: ""
