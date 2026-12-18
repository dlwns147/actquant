# E-0146 — C-0177 (V35K K3) PARK 타당성: 지정된 2↔4 교환 하나의 E[W]

status: done (probe p1)

## Answer
**mean W = 1.000 (32 trace 모두 W > 0.999999) ≥ 0.8 → 사전 규칙대로 가중 selector 폐기 (C-0177 닫음).** 남는 것은 직접 coupled selection이고, 이는 arXiv:2502.01754의 적용이다 (re-gate의 REJECT 규칙). 교환 하나(층 0 head 1: 2→4, head 0: 4→2)에서 post-sampler TV는 step당 평균 0.027(trace별 0.017–0.040)이고 step의 23–57 %에서 d_t > 1e-3이라, 4K 이상 출력에서 두 배정이 한 번도 갈라지지 않을 확률은 사실상 0이다. Codex의 missing(32문항 비용·2차 모멘트 pilot)은 `mean W ≤ 0.5`일 때의 다음 단계라 실행하지 않았다.

## Setup check
- 두 plan의 packed state bytes 동일: 6,998,368 = 6,998,368 (기준 6,998,368); head 768개 중 정확히 2개만 다름 (`results/pair.json`).
- 동일 plan A 두 번, trace 1개 solo: d_t = 0 **정확히** (8,445/8,445 step, probs bit 동일). 동일 plan A 두 번, 32 trace 배치: 32개 모두 d_t = 0 정확히 → 아래 d_t는 배치 잡음이 아니라 plan 차이.

## 사전 지정한 교환 (trace 실행 전, calibration 자료만 사용)
- 화면(screen): clean-s0 Eq. 8 DP(E-0144 비용, 메뉴 {2,3,4,6,8}, 7 MB)에서 발산 head (19,14), (19,15), (22,16), (22,17)을 ≥ 4 bit로 제한 → plan A (screen 없는 clean s0와 11 head 다름, 모두 ≥ 4 bit로 유지됨).
- 규칙: (층, head) 순서 스캔, A의 첫 2-bit head ↔ 첫 4-bit head (flagged 제외). 결과: head (0,1) 2→4, head (0,0) 4→2. 둘 다 flagged를 건드리지 않으므로 A, B 둘 다 screen 통과. 시도한 pair는 1개(스캔 첫 후보).

## Result
| | 값 |
|---|---|
| 32 trace (A0 길이 ≥ 4,108, 최대 16,384) mean W | **1.0000** |
| trace별 W 최소 / 중앙 / 최대 | 1.0000 / 1.0000 / 1.0000 (1 − W 가 가장 큰 trace도 ~1e-6 미만; 처음 1,024 step만으로 W ≥ 0.999997) |
| mean d_t (trace 평균의 최소 / 중앙 / 최대) | 0.017 / 0.026 / 0.040 |
| Σ_t d_t 최소 | 79 (최소 trace T = 4,108) |
| solo 1 trace A vs B | W = 1.0, mean d_t = 0.025, d_t 정확히 0인 step 5,213 / 8,445 |
| 대조: A vs A (배치 32) | d_t ≡ 0 |

trace별 표: `results/w_table.md`.

## differs / same
- differs: 정확도가 아니라 두 배정 사이의 step별 teacher-forced post-sampler TV; 교환 하나.
- same: A0 trace(원 P52DB7 gen_ids, K3 g128 KV, W4 AWQ, 배포 sampler T = 1 / top-k 20 / top-p 0.95), fq125 state 경로, 두 배정 모두 같은 trace를 같은 배치 구성으로 받음.

## Limits
- 이 결과는 스캔 규칙이 지정한 pair 1개에 대한 것이다. 이 pair는 층 0의 head 0을 4→2로 내려 Eq. 8 비용이 크게 늘어난다(Δcost ≈ +8.7e-5, head 0 2-bit 비용 9.2e-5 대 4-bit 5.4e-6). Eq. 8 상 거의 동률인 다른 교환은 d_t가 훨씬 작을 수 있다. 다만 W < 0.8이 되려면 d_t의 trace 평균이 ~1e-4 아래여야 하고(8K step, 상수 d 가정), 여기 값은 그보다 약 300배 크다. 이 pair에 대한 판정이며 "모든 2↔4 교환"의 판정은 아니다.
- post-sampler 분포는 top-20 + top-p 0.95를 내 코드로 복원했다(두 배정에 같은 함수). vLLM 내부 sampler와 bit 일치 점검은 하지 않았다.
- trace는 A0(= 비-screen DB7 plan)가 생성한 것이다. A/B 어느 쪽 자기 trajectory도 아니다(teacher-forced).
- 정확도·Codex pilot은 측정하지 않았다.

## Calls
- 2026-12-18 p1 (Sonnet): `code/{plan146.py, run146.py, run146.sh, ana146.py}`, `results/{pair.json, AB.json, AA_noise.json, solo_AB.json, w_table.md, probes/p1.md}`, `jobs.jsonl`. gs15 GPU 0–3, 약 0.8 GPU-h (상한 1). 원시 분포 npz 201 MB는 `/SSD/actquant_rloop/E-0146/out`(repo 밖).
