# E-0128 report

## probe p1

**상태 (12-15 00:55, exec_p1): 도구는 다 만들었고 GPU 대기 중입니다.** gs15 GPU 0·5는 E-0124가, 1·2·4는 E-0121 p1d가 쓰는 중이라(약 03:00에 비는 것으로 알고 있음) 아직 GPU 실행 결과가 하나도 없습니다. Slurm H200 / B200 개발 작업은 시작 예상이 12-15 16:13 ~ 12-16 11:37이라 취소했습니다(gs15가 먼저 빔). 아래는 CPU에서 확인한 사실과, 아직 안 돌려 본 것의 구분입니다.

### 사실 (1) 인코딩과 바이트 장부 (끝남, `code/enc128.py`, `code/check128.py`)
- 변수 112개: attention 층 8개 × (K 비트, V 비트) = 16개(각 {4, 3, 2}. 16비트는 vllm121 / sched121의 정적 KIVI 지도가 {2, 3, 4}만 지원해서 뺐습니다) + GDN 층 24개 × 헤드 그룹 4개 = 96개(폭 {fp32, 16, 8, 6, 4, 2}). 헤드 그룹: calib118의 2비트 비용으로 층 안에서 헤드를 순위 매겨 8개씩 묶음(G = 4 그대로).
- f2 = KV 바이트 / 토큰 = Σ(32 w + 8) (64 유닛), f3 = 상태 바이트 = Σ head_bytes + PW 큐(768 헤드 전부) + scratch + conv (전부 fp32이면 FP32 + conv). 길이 L의 총합 = f3 + RING + up128(L) × f2 + QRING + STAGE.
- **E-0124 joint 플랜 30개(서로 다른 플랜 18개)에 대해 plan124 장부와 정확히 일치**(KV B/token, KV 바이트, 상태 바이트, 총 바이트 모두): `ledger check: ok 30 mismatch 0`. E-0124 플랜은 헤드마다 폭이 달라 이 그룹 인코딩 안에 정확히는 못 들어가므로, 인코딩 자체의 확인은 무작위 200개 인코딩에서 `f3(x)` = 헤드 단위로 다시 센 바이트 일치로 했습니다.

### 사실 (2) 빠른 평가기 `code/eval128.py` (코드 완성, GPU 실행 전)
- 모델을 한 번 올리고 플랜을 계속 바꿔 가며 평가합니다(플랜마다 다시 올리지 않음). KV 지도는 `vllm121.MIX['QM'].copy_`로 제자리 교체, 상태 플랜은 E-0125 `fq125`(제자리 fake quant) 플랜 표 교체. 작업은 `inbox/<id>.json`, 결과는 `cells/<id>.{npz,json}`, 여러 worker가 `claims/` mkdir로 나눠 가짐.
- 상태 경로: E-0125 빠른 경로를 씁니다. 근거는 E-0125 report의 JSD 동등성(PK-S20 / K3-S20 / PK-S30에서 새 − 옛 짝 차이가 잡음 안)입니다. 단 E-0125의 S30@160 정확도 차이(−4.4 ± 2.0)는 추가 seed 결과가 아직 report에 없어 **미결**이므로, S20 / S30 칸은 옛 경로와 비트 단위로 같지 않고(설계상) "잡음 안"으로만 검증합니다. 전부 fp32인 플랜은 vLLM 자기 커널(fused 끔)이라 E-0118 PK와 비트 경로가 같습니다.
- KV 스케줄: 정적 지도, cap 없음(mb 400 → B_b ≥ 16K, 압축 없음). 즉 f1은 플랜의 양자화 효과만 보고, cap과 길이는 나중에 lookup이 바이트로 적용합니다. 따라서 E-0124의 L8K 플랜 7개(cap 때문에 8K 이후 압축이 일어남)는 이 f1과 같은 잣대가 아닙니다.

### 사실 (3) 싼 평가 변형의 충실도 (끝남, CPU, `code/cheap128.py`, `results/cheap128.json`)
- 이미 잰 칸 74개(E-0118 p6 칸 52개(ALL32f 제외) + E-0124 칸 22개(A0 제외))의 위치별 JSD로, 전체 프로토콜(120 trace, last512 평균)과 Spearman을 비교했습니다.

| 변형 | trace 수 | 토큰 비율 | Spearman (전체 74칸) | p6 칸 | E-0124 칸 |
|---|---:|---:|---:|---:|---:|
| 전체 (기준) | 120 | 1.00 | 1 | 1 | 1 |
| last256 창 | 120 | 1.00 | 0.9984 | 0.9995 | 0.9941 |
| 무작위 40 trace (20회 평균 / 최소) | 40 | 0.33 | 0.9975 / 0.9927 | | |
| 무작위 20 trace (평균 / 최소) | 20 | 0.17 | 0.9931 / 0.9816 | | |
| 길이순 균등 40 (`strat40`) | 40 | 0.331 | **0.9993** (Kendall 0.9896) | 0.9997 | 0.9891 |
| 길이순 균등 30 | 30 | 0.249 | 0.9980 | 0.9986 | 0.9881 |
| 짧은 60 trace(≤ 8K) | 60 | 0.279 | 0.7764 | 0.8226 | 0.5385 |
- 짧은 trace만 쓰면 순위가 무너집니다(긴 호라이즌 오차가 안 보임). `strat40`(길이순으로 줄 세워 균등하게 40개)은 기준 0.95를 크게 넘었습니다. 한계: 74칸은 서로 많이 다른 칸(PK / S15–S50 / K3 / joint)이라 순위가 쉽게 맞고, E-0124 칸끼리(가까운 플랜)는 0.989입니다. **속도 이득은 GPU에서 재야 알 수 있어서**(trace 40개여도 마지막 16K 걸음 수는 같음) 선택은 `decide128.py`가 GPU-s 비율 ≥ 1.5배일 때만 cheap을 고르게 해 두었습니다. 아직 못 쟀습니다.

### 사실 (4) 탐색기 `code/search128.py`, 조회 `code/lookup128.py` (CPU에서 가짜 평가기로 돌려 확인)
- DOE = 균일 모서리 18개(상태 6수준 × KV 3수준, 전부-fp32 상태 · 전부-2비트 포함) + Sobol 30 = 48점 → surrogate(RBF cubic = predictor/rbf.py와 같은 식(scipy), ARD-Matern GP; 점이 113개 미만이면 RBF 꼬리는 상수) on sqrt(f1), 반복마다 held-out Kendall이 좋은 쪽 사용 → NSGA2(pymoo, 정수 SBX/PM) on (예측 f1, f2, f3) → search.py의 `SubsetProblem`(그대로 복사)로 12개 선택 → 측정 → 다시 적합. `archive/iter_<k>.json`에 측정점 · front · 적합 R² / Kendall · HV. 멈춤: 64 GPU-h 또는 HV 증가 < 1 %(3회 연속).
- **바꾼 점(이유):** 이미 잰 E-0124 / E-0118 칸을 surrogate 학습점(DOE)으로 쓰지 않았습니다. 그 칸들은 PK 스케줄(16 → 8 → 4 → 2비트)이나 cap 압축을 포함하거나 헤드별 플랜이라 이 정적 · cap 없음 · 그룹 인코딩에 들어가지 않아서입니다. 대신 충실도 검사(사실 3)와 known-answer에만 씁니다.
- 가짜 평가기(f1 = 합성 함수)로 DOE → 4회 반복이 끝까지 돌았고 `archive/iter_k.json`이 만들어졌으며 `lookup128.py`가 표를 냅니다(실제 값은 아님).

### 돌리는 방법
- helper `E-0128/disp128` (`bg`, pid 1101444, 12 h): 60초마다 gs15 GPU를 보고, 1 GB 미만으로 3번 연속 비어 있는 GPU(3·6·7 제외)에 순서대로 ① `tm128.sh full`(3 플랜 한 모델 속도), ② `tm128.sh sub`(trace 40개), ③ `ka128.sh`(known-answer 4개: A0, PK-fp32@128, K3-fp32@128, PK-S20@128), 그 뒤부터 탐색 worker를 넣습니다. ①②가 끝나면 `decide128.py`가 `run/protocol.json`을 써야 worker가 시작합니다. 검색 driver(`search128.py`, GPU 없음)는 gs15 aqrl_main에서 이미 돌고 DOE 48개를 `run/inbox`에 올렸습니다. worker가 3번 빨리 실패하면 helper가 새 worker를 막습니다.
- 아직 GPU에서 한 번도 안 돌려 봤으므로 위 eval128 / ka / tm 코드는 **py_compile만** 통과했습니다.

### 호출 기록
- 2026-12-15 exec_p1 (sonnet, 이번 호출): 위 도구 작성 · CPU 검증. 새 파일 `experiments/E-0128/code/*`(vllm111 / 113 / 121, sched118 / 121, bytes116, s32_118, fq125, reservation.json는 E-0125 코드의 복사본, 고치지 않음), `results/{calib128.npz, cheap128.json, sub40.json}`. gs15 `/SSD/actquant_rloop/E-0128`(teacher_A0.pt 1 GB 복사, calib118.pt, items, p6, run/, ka/, tm/), 데이터 저장소 `/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0128`(Slurm 개발용 복사 + cells124/ = E-0124 칸 npz 복사본, 끝나면 지울 것).
