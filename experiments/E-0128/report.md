# E-0128 report

## probe p1

**상태 (12-15 01:40, exec_p1): `running_waiting_gpu` — 도구는 다 만들었고 helper가 GPU를 기다리는데, 지금은 막혀 있습니다.** (a) gs15 GPU는 이 호출 내내 꽉 찼습니다(0·5 E-0124, 1·2·4 E-0121 p1d, 7 다른 작업. 01:04에 GPU 4가 잠깐 비었지만 곧 다른 작업이 잡음). (b) 01:07에 p2 호출이 `code/BLOCK128` 파일을 만들어 내 helper(`E-0128/disp128`, pid 1101444, 12 h, `process/helpers/E-0128-disp128.log`)가 GPU를 새로 잡지 못하게 해 두었습니다(내가 넣은 안전장치를 p2가 쓴 것으로 보고 그대로 둠, 지우지 않음). p2의 fast128이 충실도 검사를 통과하면 탐색은 그 평가기로 바꾸는 편이 맞습니다(아래 "전환"). 그래서 **GPU 실행 결과는 아직 하나도 없습니다**: 평가기 속도 전 / 후, known-answer, 탐색 반복, front, 선택표, GPU-h는 모두 비어 있고, 지금까지 쓴 GPU-h는 0입니다. Slurm H200 / B200 개발 작업(1783302, 1783318)은 시작 예상이 12-15 16:13 ~ 12-16 11:37이라 내가 취소했습니다.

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

### 전환 (p2가 통과했을 때)
- `code/BLOCK128`을 지우면 helper가 ①tm-full ②tm-sub ③ka(known-answer 4개)를 빈 GPU에 차례로 넣고, ①②가 끝나면 `decide128.py`가 `run/protocol.json`을 써서 탐색 worker(`eval128`)가 시작합니다. 탐색 driver는 이미 돌고 있어 DOE 48점이 `run/inbox`에 쌓여 있습니다.
- fast128로 바꾸려면: `run/inbox`의 평가를 맡는 worker를 fast128 기반으로 교체하면 됩니다(입력 json = `{id, W[8][4][2], state_bits[24][32]}` 그대로, 출력 `cells/<id>.json`의 `last512`, `whole`, `pos8_16K`, `sec`, `top1_mean`, `count_not_one`, `token_mismatch`, `preempted`, `over_rows`, `per_item`). driver(`search128.py`)는 평가기를 모르므로 수정이 필요 없습니다. 단 f1의 잣대가 eval128(전체 decode replay)과 다르면 archive를 섞지 말고 새 `--root`로 시작해야 합니다.

### 호출 기록
- 2026-12-15 exec_p1 (sonnet, 이번 호출): 위 도구 작성 · CPU 검증. 새 파일 `experiments/E-0128/code/*`(vllm111 / 113 / 121, sched118 / 121, bytes116, s32_118, fq125, reservation.json는 E-0125 코드의 복사본, 고치지 않음), `results/{calib128.npz, cheap128.json, sub40.json}`. gs15 `/SSD/actquant_rloop/E-0128`(teacher_A0.pt 1 GB 복사, calib118.pt, items, p6, run/, ka/, tm/), 데이터 저장소 `/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0128`(Slurm 개발용 복사 + cells124/ = E-0124 칸 npz 복사본, 끝나면 지울 것).

## probe p3

**상태 (12-15, exec_p3): `waiting_p2`.** 단계 1·2(DP 코드, 비용 v0, front v0, lookup 비교)는 CPU에서 끝났습니다. 단계 3·4(v1 비용, 가법성 시험)는 p2의 fast128이 충실도 검사를 통과해야 시작할 수 있는데, 이 호출 시점에 p2 보고(`## probe p2`)가 없고 jobs.jsonl에도 fast128 통과 줄이 없습니다. GPU는 쓰지 않았습니다(0 GPU-h). 판정은 하지 않습니다.

### 사실 (1) `code/dp128.py`
- 그룹 112개 = enc128 변수(KV 16개: 폭 {4, 3, 2}, 상태 96개: 폭 {fp32, 16, 8, 6, 4, 2}). 선택지마다 (KV 바이트/토큰, 상태 바이트, 비용)을 가집니다.
- 두 축은 정확한 정수 칸입니다. KV 축 = 폭 합 S (f2 = 128 S + 512, 33가지). 상태 축 = 그룹 바이트 / 2048 (폭 6가지 모두 2048의 배수라 오차 없음, 0–24,576칸). 칸마다 최소 비용과 되짚기 표를 둡니다.
- **정직하게 적어 둘 점:** 그룹이 서로 겹치지 않아서 2-D 표는 `T[S, b] = Ckv[S] + Cst[b]`입니다. 코드는 KV 표와 상태 표를 따로 채우고, 둘의 곱을 2-D 표로 씁니다(이 분해는 E-0121이 이미 쓴 것과 같습니다). 비지배 점 = 두 1-D front의 곱입니다. 전부 fp32 상태만 큐가 없어 true f3가 더 낮으므로, 그 점이 지배하는 점을 따로 지웁니다.
- 장부 확인: 출력한 플랜 46개마다 `enc128.plan_json`의 f2, f3가 DP 칸의 바이트와 일치하는지 assert했고 통과했습니다. 플랜 json은 `results/dp/v0/plans/fp<idx>.json`(enc128 형식 + `id`, `cost`)입니다.
- **실행 시간(login 노드, CPU):** DP 0.07 s, front 만들기까지 합계 0.08 s, 전체 프로그램(표·플랜 쓰기 포함) 0.3 s.

### 사실 (2) 비용 v0와 front v0
- 출처와 단위:
  - KV: E-0121 `kvcal121.pt`의 `cost` (HF teacher-forced, 32서열 × 위치 127–2,046, 65칸 JSD, 단위 nats) × β 0.7648(`fit121b.json`). 그룹 비용 = 그 층 K 또는 V의 KV 헤드 4개의 합. 복사본 `results/kvcal121_cost.npz`.
  - 상태: E-0118 `calib118`(= `results/calib128.npz`, Eq.8 비용, 헤드 768 × 폭 6) × α 0.02056. 그룹 비용 = 그룹 헤드 8개의 합(fp32 = 0).
  - 둘 다 **짧은 보정(2,048 토큰)** 비용입니다. 긴 호라이즌 단위 비용이 아닙니다(그것이 v1).
  - KV 단위 하나만 바꿔도 약 1e-4의 바닥값이 있어(E-0121 사실 2), 모든 KV 선택지에 같은 바닥이 들어가 있습니다. 그래서 예측 비용 최솟값이 5.31e-3(K4V4 + fp32 상태)이고, 이 값은 KV 바닥이며 실제 오차가 아닙니다.
- front v0: KV front 33점 × 상태 front 2,192점 = 72,336 → 비지배 **71,874점**(비용 5.31e-3 – 5.81).
- lookup(B = 1, 예측 비용 = α, β 곱한 합, 바닥 포함):

| M MB | L | 예측 비용 | KV MB | 상태 MB | 총 MB | 플랜 |
|---|---|---|---|---|---|---|
| 96 | 4K | 5.311e-3 | 44.04 | 48.74 | 95.93 | K 4.00 / V 4.00; 그룹 fp32/16/8/6/4/2 = 71/25/0/0/0/0 |
| 96 | 8K | 5.534e-3 | 75.50 | 17.34 | 95.99 | K 3.88 / V 3.62; 0/14/34/30/10/8 |
| 96 | 16K | 불가능 | | | | (RING + 16K × 최소 4,608 B/tok + 고정 > 96 MB; E-0124는 L 16,256으로 줄여 풂) |
| 128 | 4K | 5.311e-3 | 44.04 | 51.51 | 98.70 | 4/4, 전부 fp32 상태 |
| 128 | 8K | 5.311e-3 | 79.69 | 45.07 | 127.91 | 4/4; 57/39/0/0/0/0 |
| 128 | 16K | 7.543e-3 | 109.05 | 15.80 | 128.00 | K 2.88 / V 2.62; 0/11/26/19/29/11 |
| 160 | 4K, 8K | 5.311e-3 | 44.04 / 79.69 | 51.51 | 98.70 / 134.35 | 4/4, 전부 fp32 상태 |
| 160 | 16K | 5.619e-3 | 138.41 | 18.44 | 160.00 | K 3.75 / V 3.50; 0/20/32/29/11/4 |
| 192 | 4K, 8K | 5.311e-3 | 44.04 / 79.69 | 51.51 | 98.70 / 134.35 | 4/4, 전부 fp32 상태 |
| 192 | 16K | 5.311e-3 | 151.00 | 37.77 | 191.91 | 4/4; 33/55/8/0/0/0 |

- 같은 칸 비교(바이트 분배):

| 칸 | DP v0 (KV MB / 상태 MB) | E-0124 (같은 α, β, 헤드 단위 knapsack, λ = 1) | E-0121 JNT |
|---|---|---|---|
| M128 L16K | 109.05 / 15.80 (KV 6,144 B/tok) | 109.05 / 15.80 (6,144 B/tok) | KV 6,144 B/tok (K 20×2b / 40×3b / 4×4b) |
| M160 L16K | 138.41 / 18.44 (≈ 7,900 B/tok) | 138.94 / 17.92 (7,968) | 7,968 B/tok |
| M96 L8K | 75.50 / 17.34 | 75.76 / 17.09 (λ = 1) | 8,224 B/tok |
| M128 L8K, M160 L8K | 79.69 / 45.07, 79.69 / 51.51 (fp32) | 79.69 / 45.16 (4/4), 79.69 / 51.51 (fp32) | 4/4 |
- DP v0는 E-0124 / E-0121 JNT와 **같은 가법 모형, 같은 α·β**를 쓰므로 고른 바이트 분배가 거의 같습니다(M128 L16K는 바이트까지 일치). 차이는 상태 선택지 단위(그룹 8헤드 한 폭 vs 헤드마다)와 L 줄이기(E-0124는 96 / 16K를 L 16,256으로 풂)뿐입니다. 따라서 v0 lookup은 새 정보를 주지 않습니다. 새 정보는 v1(긴 호라이즌 단위 비용)에서만 나옵니다.

### 단계 3·4 (대기): 정확한 명령
fast128 통과(p2 보고 또는 jobs.jsonl) 확인 뒤, gs15에서(`$R` = `/SSD/actquant_rloop/E-0128/run_p3`, fast128을 한 모델로 계속 돌리는 p2의 방식 그대로, 새 평가기를 만들지 않음):
1. 단위 플랜 513개(base 1 + KV 32 + 상태 480; 단위는 x = 0(KV 4/4, fp32 상태)에서 하나만 바꿈): `python3 code/unit128.py mk $R/inbox code/../results/calib128.npz code/reservation.json`
2. p2가 정한 fast128 호출(`--inbox $R/inbox --out $R/cells`, p2 report의 인자 그대로, 필요하면 `--sub results/sub40.json`)로 513개 평가.
3. 비용 v1: `python3 code/unit128.py col $R/cells results/costs_v1.npz` → front v1: `python3 code/dp128.py --costs results/costs_v1.npz --out results/dp/v1`
4. front v1 플랜 46개(`results/dp/v1/plans/fp*.json`)를 inbox로 복사해 fast128로 재고(20–30개를 f2, f3에 걸쳐 고르려면 `plans/`에서 일부만 복사), `python3 code/addit128.py results/dp/v1 $R/cells`가 Spearman / Kendall과 표를 냅니다. 전체 p6 프로토콜 6점과, E-0124 · p6 · p1 archive 칸이 DP front를 지배하는지 비교는 그다음에 합니다.
- 코드는 `py_compile`과 513 플랜 쓰기까지만 확인했고 GPU에서는 아직 안 돌려 봤습니다. `unit128.py col`과 `addit128.py`는 실제 cells로 시험하지 못했습니다.
- v1은 base가 A0(bf16 KV)가 아니라 x = 0(KV 4/4 비트)입니다. enc128에 KV 16비트가 없기 때문입니다.

### 호출 기록
- 2026-12-15 exec_p3 (sonnet): 새 파일 `code/{dp128.py, unit128.py, addit128.py}`, `results/{dp/v0/, kvcal121_cost.npz}`. CPU만 사용(GPU-h 0). 로그인 노드 scratchpad에 CPU torch를 임시로 설치해 kvcal121.pt를 읽었고, 임시 파일은 정리했습니다.

## probe p3h

**상태 (12-15, exec_p3h): `done` — p3e 48칸 + p3b DP 픽 12칸 모두 120행으로 완성. 탐색적, 판정 없음.**

finding: 한 번의 탐색(DP) 픽은 cap 128 / 160 / 192에서 최고 완전 정적 칸과 1 SE 이내이거나 더 좋지만(−1.4 ± 2.5, +0.3 ± 1.7, +3.3 ± 2.2), cap 96(@8K)에서는 최고 칸 K3-S30보다 −2.5 ± 2.2 (1.1 SE) 낮아 사전 등록 기준(모든 cap)을 근소하게 충족하지 못함.

### 사실 (1) 완전성 점검
- p3b DP 픽 12 / 12: 각 120행(문항 × seed 1개), 이상 없음.
- p3e 48개 중 **24개(fp32 칸 PK-fp32, K3-fp32 전부)가 실패**: `run125.py`가 `E125_FQ=1`이면 `--s32` 플랜을 요구하는 assert(`acc128c.sh`가 fp32 칸에도 `E125_FQ=1`을 켠 버그), 시작 3 s 만에 rc 1. S20 / S30 24개는 정상.
- 수정: `code/acc128c.sh`는 상태가 fp32이면 `E125_FQ`를 켜지 않음(vLLM 기본 fp32 상태, 가짜 양자화 없음). 실패 claim(root 소유라 컨테이너 안에서 `rm`)을 지우고 GPU 0 · 1 · 5에 작업자 3개로 24개 재실행(GPU당 한 칸, 칸당 ~8 min, 새 칸 없음). 24개 모두 rc 0. 최종 48 / 48, 모두 120행.
- 주의: fp32 칸은 FQ 빠른 경로가 아니라 vLLM 기본 fp32 상태 경로입니다(S20 / S30과 DP 픽은 FQ). 같은 경로는 아니지만 fp32 상태는 양자화가 없어 FQ 유무가 의미를 갖지 않습니다. 경로 차이는 확인하지 않았습니다.

### 사실 (2) 비교 (DP 픽 − 칸, 문항 평균 차이 ± 문항 군집 SE, 120 문항 × 3 seed 쌍)
| cap | DP 픽 % | vs K3-fp32 | vs K3-S20 | vs K3-S30 | vs PK-fp32 | 최고 정적 칸 | DP − 최고 | 1 SE 이내/우위 |
|---|---|---|---|---|---|---|---|---|
| 96 (8K) | 75.6 | +4.7 ± 2.3 | −0.3 ± 2.1 | −2.5 ± 2.2 | +26.9 ± 3.1 | K3-S30 78.1 | −2.5 ± 2.2 | **아니오** |
| 128 | 80.0 | −1.4 ± 2.5 | +1.7 ± 2.5 | +1.4 ± 2.1 | +13.9 ± 2.6 | K3-fp32 81.4 | −1.4 ± 2.5 | 예 |
| 160 | 83.1 | +0.3 ± 1.7 | +5.0 ± 2.2 | +2.8 ± 1.9 | +6.9 ± 2.0 | K3-fp32 82.8 | +0.3 ± 1.7 | 예 |
| 192 | 85.0 | +3.3 ± 2.2 | +8.3 ± 2.1 | +4.2 ± 2.1 | +5.6 ± 2.4 | K3-fp32 81.7 | +3.3 ± 2.2 | 예 |

### PoC 결정 줄 (사전 등록)
- "모든 cap에서 DP 픽이 최고 정적 칸과 1 SE 이내이거나 더 좋음": **cap 96에서 충족 못 함** → PoC 성공 기준 미충족. 손실 cap = 96(@8K), −2.5 pt (SE 2.2, 1.1 SE; 최고 칸 K3-S30, K3-S20 대비는 −0.3 ± 2.1). 나머지 cap 128 / 160 / 192는 충족.
- 해석 주의(탐색적): 차이가 모두 SE 1–1.1배 수준이라 2 SE 기준으로는 어느 cap도 최고 정적 칸과 구분되지 않습니다. 같은 seed가 아닌 경로 차이, 평가기가 정적 KV(퇴출 없음)인 점, 문항 120개는 그대로 남은 한계입니다. 판정은 PI 몫.
- 이전(p3b 부분값, 옛 경로 칸 기준) cap 160 "vs 최고 칸" −10.5 등은 무효(p3e 사실 1)였고, 완전 칸 기준 값은 위 표입니다.

### 호출 기록
- 2026-12-15 exec_p3h (sonnet): `code/acc128c.sh` 수정; gs15 p3e fp32 24칸 재실행(~1.2 GPU-h × 3 GPU 병렬 ≈ 3.2 GPU-h), `results/p3e/{ana_e.md, ana_e.json}`.

## probe p3e

**상태 (12-15 05:4x, exec_p3e): `waiting_gpu` — p3b 정확도 큐가 아직 끝나지 않았고(pu 6 / 12) gs15 GPU 0·1·5에 빈 자리가 없어, 새 GPU 실행은 하나도 시작하지 못했습니다 (0 GPU-h). 비교 칸 48개 작업 큐와 작업자 3개는 올려 두었고 GPU가 비면 스스로 시작합니다. 판정 없음.**

### 사실 (1) K3-S30 @160 의 98.0 % — 짝짓기 버그가 아니라 **미완성 칸**
- E-0124 `acc_picks.md`의 "K3-S30, 98.0 %"와 p3b 보고의 같은 값은 gs15 `E-0121/grid/m160/pu_K3-S30.jsonl`에서 나옵니다. 이 파일은 **98행, 43문항**(seed 0 / 1 / 2 = 30 / 34 / 34행)뿐입니다. 정상 칸은 360행(120 × 3). 평균 생성 길이 4,952 토큰, cap hit 0 → 쉬운 문항만 먼저 끝난 **중도 중단 칸(p1 초기 grid, 같은 날 09:27)**입니다. 같은 캡의 K3-S20 옛 파일도 51행에서 멈춘 것이 같은 디렉터리에 있고, 완전한 K3-S20@160(`grid1d`, 360행, 79.7 %)이 그것을 덮어썼습니다. **K3-S30@160은 `grid1d`에 다시 돌린 적이 없어서** 불완전한 파일이 그대로 남았습니다(`p1d_tables.md`에도 이 칸이 없음).
- 분석 스크립트(`ana124acc.py`, p3b `ana128acc.py`)는 `best = max(평균 정확도)`로 최고 칸을 고르는데 완전성 검사가 없어서 이 98 %(쉬운 43문항, 문항 짝이 맞는 43개만 비교)가 "최고 칸"으로 뽑혔습니다. 즉 **E-0124 / p3b 표의 cap 160 "vs 최고 칸" 열(−13.3, −10.5)은 무효**입니다. cap 96 / 128의 최고 칸(K3-S20 78.1, PK432-S20 80.3)은 360행 완전 칸이라 영향 없음.
- 새 스크립트 `code/ana128e.py`는 완전 칸(120문항 × 3 seed = 360행)만 "최고 정적 칸" 후보로 씁니다. cap 160의 K3-S30은 이번 큐의 새 빠른 경로 칸으로 처음 완전하게 측정됩니다.

### 사실 (2) 이 호출이 올려 둔 것
- `code/acc128c.sh <gpu>`: 같은 E-0125 빠른 경로(`E125_FQ=1 run125.py`, p1d 규칙, 120문항, cap 16,384, max-seqs 128, util 0.85)로 비교 칸을 (칸, seed) 한 작업씩 돌립니다. **작업마다 직전에** GPU 사용량 < 1,500 MiB(20 s 간격 3회)와 p3b `acc128.sh` 작업자가 없는지를 확인하고, 아니면 기다립니다.
- 큐 `p3e/queue.txt` 48줄 = {PK-fp32, K3-fp32, K3-S20, K3-S30} × cap {192, 96, 128, 160} × seed 0–2, seed 우선 순서(앞 seed부터 완성). 재사용할 빠른 경로 행은 없었습니다(E-0125 p1 행은 PK-S20@128, PK-S30@160뿐이라 요청한 칸이 아님).
- 작업자 3개: gs15 GPU 0, 1, 5 (2, 3, 4, 6, 7은 쓰지 않음). 지금 GPU 0·5는 p3b 작업, GPU 1은 다른 사용자(61 GB)가 쓰는 중이라 모두 대기.
- 분석 `code/ana128e.py` (gs15 `p3e/`에서 실행): cap별 DP 픽 vs 각 비교 칸을 (문항, seed)로 짝지어 문항 평균 차이, 문항 군집 SE, 최고 완전 정적 칸과 "1 SE 이내 또는 더 좋음" 판정 줄을 `ana_e.md`로 냄.
- 예상: 48작업 × ~9 min ≈ 7.2 GPU-h (p3b 예산 24 중 지금까지 ~4 + 정확도 진행분 → 안에 들어옴), GPU 3개가 비면 약 2.5–3 시간.

### 결정 줄 (아직 못 채움)
- "한 번의 탐색(DP) 픽이 모든 cap에서 최고 정적 칸과 같거나(1 SE 이내) 더 좋은가": **데이터 없음.** 부분 값(p3b, 1–2 seed)은 cap 96 −1.4 ± 3.3 (vs K3-S20, 옛 경로 칸), cap 128 −0.3 ± 3.4 (vs PK432-S20, 옛 경로)이고, 옛 경로 칸과 빠른 경로 사이에 −1.9 pt 차이가 있어 이 비교는 아직 결론에 쓰지 않습니다.

### 다음 호출이 할 일
1. gs15에서 `ls p3b/acc/pu_*.jsonl | wc -l` = 12이고 `p3e/acc/pu_*` = 48인지 확인(`p3e/claims`, `jobs_gs15.jsonl`의 rc). 실패 작업은 `p3e/claims/<tag>_k<seed>` 디렉터리를 지우면 작업자가 다시 집지만 작업자가 이미 끝났으면 `acc128c.sh`를 다시 띄움(`queue.txt`를 그대로 두어도 claim된 것은 건너뜀).
2. p3b: `cd /SSD/actquant_rloop/E-0128/p3b && python3 ../code/ana128acc.py`(cap 160 최고 칸 열은 무효, 위 사실 1). p3e: `cd ../p3e && python3 ../code/ana128e.py` → `ana_e.md` / `ana_e.json`을 `results/p3e/`로 복사, 표와 결정 줄 채움.
3. 같은 경로 확인: 작업이 모두 끝나면 K3-S20@128 · K3-S30@160 빠른 경로 vs 옛 경로(E-0121 p1d) 차이도 한 줄로.

### 호출 기록
- 2026-12-15 exec_p3e (sonnet): 새 파일 `code/{acc128c.sh, ana128e.py}`, gs15 `p3e/{queue.txt, items/}`; 작업자 3개 실행 중. 로컬 임시 파일은 scratchpad의 queue.txt뿐.

## probe p3d

**상태 (12-15, exec_p3d): `waiting_fast128`.** CPU로 되는 부분(ā, DP 코드)만 했고, GPU 단계(깊이 gain g_l, 쌍 상호작용, σ/μ 2K 패스)와 v1 비교는 하지 않았습니다. 이유: 이 호출 시점에 p2 보고(`## probe p2`)와 p3b 보고가 없고 jobs.jsonl에 fast128 충실도 통과 줄도 없습니다(fast128은 p2에서 아직 수정·시험 중). 새 평가기는 만들지 않았습니다. 쓴 GPU-h: 0. 판정 없음.

### 사실
- (1) ā: `code/abar_p3d.py`가 gs15 컨테이너에서 Qwen3.5-4B 가중치의 A_log, dt_bias를 읽어 ā = exp(−exp(A_log)·softplus(dt_bias))를 냅니다(입력 항 a = 0으로 둔 대용값; 2K 패스에서 잰 평균으로 바꿀 예정). GDN 24층 × 32헤드: ā 최소 3.5e-5, 중앙값 0.965, 최대 0.99989, ā > 0.999인 헤드 8.98 %. 결과 `/SSD/actquant_rloop/E-0128/p3d/abar.npz`(A_log, dt_bias, abar0, lin_layers). 층 배치는 config의 layer_types(attention = 3, 7, …, 31)와 일치.
- (2) `code/dpprop128.py`(CPU, numpy, py_compile 통과): 모델 J(x) = Σ w_l c_u + ½ Σ C_uu' d_u d_u', w_l = Π_{m>l} g_m² (이후 층들의 gain 곱), d_u = √c_u, C = 측정한 쌍 상호작용. 깊이 부분은 w가 고정이라 dp128의 2-D DP를 비용만 바꿔 그대로 쓰고, 교차항은 현재 선택에서 선형화해 비용에 더하고 DP를 2–3번 다시 돌립니다. 자체 시험: g = 1, C = 0이면 가법 DP front와 완전히 같음(합성 비용, 55,591점) — 통과.
- **정직하게 적어 둘 점:** 오차가 스칼라 에너지로 선형 전파되면 깊이 전파는 층별 고정 가중치(w_l)로 줄어서, 가법 DP와 달라지는 것은 가중치와 교차항뿐입니다. 선택에 따라 g_l 자체가 바뀌는지(비선형)는 gain 측정에서 같은 층을 두 폭으로 재서 확인해야 하고, 지금 코드는 그것을 넣지 않았습니다.

### 대기 단계: 정확한 명령 (fast128 통과 + p3b v1 비용 확인 뒤)
1. σ/μ, F_h, KV ρ_l: 비벤치(wikitext) 2K 패스 1번(GPU ≈ 0.3 h, 아직 스크립트 없음 = `pieces_p3d.py` 작성 필요).
2. g_l: 32개 층 출력에 작은 고정 섭동 주입 플랜을 fast128 inbox에 넣고 출력 JSD 읽기 → `gains.npz`(`g` [32]); 쌍 6–10개 → `pairs.npz`(`C` [112,112]).
3. `python3 code/dpprop128.py --costs results/costs_v1.npz --gains gains.npz [--pairs pairs.npz] --out results/dp/prop`
4. 20–30점 predicted vs measured JSD(Spearman, MAE)는 `addit128.py`의 cells를 재사용; 캡 96/128/160/192 MB × 16K의 서로 다른 선택은 `results/dp/prop/picks/`와 jobs.jsonl 한 줄로 p3b에 넘김.
- 예상 GPU-h: 2K 패스 0.3 + gain 32점 + 쌍 10점 + front 점 30개 ≈ fast128 플랜 약 75개 → 6 GPU-h 안.

### 호출 기록
- 2026-12-15 exec_p3d (sonnet): 새 파일 `code/{abar_p3d.py, dpprop128.py}`; gs15 `/SSD/actquant_rloop/E-0128/p3d/{abar_p3d.py, abar.npz}`. 임시 파일 정리함(gs15 /tmp에 잘못 복사한 스크립트 1개도 바로 지움).

## probe p3b

**상태 (12-15 05:3x, exec_p3b continuation 2): `running` — 단위 비용 v1 · DP front v1 · 가법성 · dominance 점검은 끝났고, 정확도(4 plan × 3 seed)는 12개 중 6개(전부 1–2 seed)만 끝났습니다. eta 06:30. 판정 없음.**

### 사실 (1) 평가기와 v1 단위 비용
- 평가기: token-level fast128 (`--W 100000 --gt 140000`, strat 16 trace = `sub16.json`, p2 `tok_p2.sh`와 같은 인자, `docker exec aqrl_main`), 한 모델 로드 후 `--serve` 작업자 1개(gs15 GPU 1). **decode replay는 쓰지 않았습니다 (D-108).**
- 단위 플랜 513개(base 1 + KV 32 + 상태 480): 플랜당 4.2–5.2 s (상태 위주) → 약 45 분, 약 0.75 GPU-h. 513개 모두 완료, `.err` 없음. 결과 `results/costs_v1.npz` (p3d용; `kv[16,3]`, `st[96,6]`, 음수는 0으로 자름, `*_raw`에 원값). 원 셀 json `results/p3b/cells_v1/u_*.json`.
- base(A0) last512 JSD = 8.12e-05. 음수 delta 56 / 512개 (폭별 상태 2·4·6·8·16 비트 = 19 / 13 / 13 / 8 / 3개, 최소 −3.1e-06 → 잡음 수준). 단위 평균 비용(상태, ×1e-4): 16bit 0.013, 8bit 0.037, 6bit 0.129, 4bit 0.62, 2bit 2.34. KV 4→2비트 최대 2.1e-4.

### 사실 (2) DP front v1 (`results/dp/v1/`, CPU 0.05 s)
- KV front 33 × 상태 front 2,945 → 3-D front 97,185점, 한 번의 DP로 모든 (KV, 상태) 예산 쌍.
- 조회(B 1, 예측 JSD는 A0 대비 가법 합):

| M MB | L | 예측 비용 | KV MB | 상태 MB | 합 MB | 비고 |
|---|---|---|---|---|---|---|
| 96 | 16K | 불가 | | | | E-0124와 같이 L 8K로 조회 |
| 96 | 8K | 1.08e-4 | 71.3 | 21.5 | 96.0 | K 3.75 / V 3.25 |
| 128 | 16K | 4.40e-4 | 104.9 | 20.0 | 128.0 | K 2.75 / V 2.50 |
| 160 | 16K | 9.4e-5 | 132.1 | 24.7 | 160.0 | K 3.62 / V 3.25 |
| 192 | 16K | 2.2e-7 | 151.0 | 37.8 | 192.0 | K 4 / V 4, 상태 48 fp32 그룹 |

### 사실 (3) 가법성 (front 34점을 같은 평가기로 측정, `results/p3b/cells_v1/fp*.json`; 플랜당 30–50 s)
- **Spearman 0.9976, Kendall 0.9750 (n = 34)** (예측 가법 비용 vs 측정 last512). 기준 Spearman ≥ 0.95 충족.
- 측정값은 예측보다 큽니다: base 8.1e-5 가 예측에 없고, 비용이 큰 쪽은 더 어긋남(예측 0.0238 → 측정 0.0395, 가장 싼 점; 0.0040 → 0.0064; 중간 구간은 1.1–1.3배). 선형 적합: 측정 = 1.66 × 예측 − 2.5e-4.
- dominance: 이미 측정된 29개 플랜(E-0124 25개 + K3-fp32 3 cap + K3-S20, 같은 평가기·같은 16 trace 셀 `tok16/`)마다 **같은 바이트(f2' ≤ f2, f3' ≤ f3)에서 예측 최저 비용인 DP front 점을 새로 측정** (`dm_*`, `results/p3b/dm128.md`). DP 점이 측정값이 같거나 낮음: **22 / 29** (DP / A 비율 중앙값 0.86). 못 이긴 7개: K3-S20 (2.88e-4 vs 2.66e-4, +8%), M160_L16K_lam16 (1.67e-4 vs 1.53e-4, +8.5%), M128_L8K 5개(전부 같은 플랜, A는 상태 45.2 MB, DP 점 39.8 MB: 8.76e-5 vs 8.27e-5, 둘 다 A0 base 8.1e-5 근처). 가법성 조건 둘(Spearman, 지배 안 됨)의 "측정 플랜이 front를 지배하지 않음"은 **엄밀히는 위 7개에서 성립하지 않습니다**; 차이는 모두 +8% 이하이고 잡음 크기는 재측정하지 않아 모릅니다(같은 플랜 반복 측정 없음).
- 주의: 평가기는 정적 KV · 압축(퇴출) 없음이라 cap 압축이 있는 칸의 정확도 순위를 보장하지 않습니다(p2 사실 2). 기준을 통과했는지의 판정은 PI 몫이고, 이 표는 사실만입니다.

### 사실 (4) 정확도 (run125 `E125_FQ=1`, 120 문항, MATH cap 16K, seed 0/1/2, gs15 GPU 0·5, 작업 1개 ≈ 9 min)
- 러너 확인: `mkrun128.py` 장부 `ledger_ok` 4 / 4. 실행은 E-0121 p1d 규칙(ROWS 520, RECLAIM dead, OWNERCHK) + `E125_FQ=1 run125.py`.
- **비교 칸(E-0121 p1d / p1 `pu_*.jsonl`)은 run121 (옛 경로)에서 나온 값**입니다. DP 픽은 E-0125 빠른 경로 → 경로가 다릅니다 (E-0125 보고: JSD 동등, 행은 토큰별로 갈라짐). 같은 경로로 새로 돌린 비교 칸은 아직 없습니다.
- 진행 중 부분 결과 (`results/p3b/acc_dp_partial.md`, 05:24 시점; **seed 수가 모자란 중간값**, 대응 차이는 문항별 평균 → SE 문항 n = 120):

| cap | DP 픽 | 끝난 seed | 정확도 % | vs K3-fp32 | vs K3-S20 | vs 최고 칸 |
|---|---|---|---|---|---|---|
| 96 (L 8K) | M96L8 | 1 | 76.7 | +5.3 ± 3.4 | −1.4 ± 3.3 | K3-S20 78.1 (3 seed) |
| 128 | M128L16 | 1 | 80.0 | +1.4 ± 3.2 | +0.3 ± 3.0 | PK432-S20 80.3: −0.3 ± 3.4 |
| 160 | M160L16 | 2 | 82.5 | +1.7 ± 2.2 | +2.8 ± 2.3 | K3-S30 98.0 (3 seed): −10.5 ± 3.9 |
| 192 | M192L16 | 1 | 85.0 | — | — | E-0121에 cap 192 칸 없음 |

- K3-S30@160의 98.0 %는 E-0121 p1d 값이고 E-0124 보고(`acc_picks.md`)에도 같은 값이 있습니다. 이상값으로 보이나 원인은 확인하지 않았습니다.
- cap 192 비교 칸(K3-fp32, S20 등)은 E-0121에 없어서 **새로 돌려야 합니다 (아직 시작 안 함)**.

### GPU-h
- 단위 513: 0.75, front 34 + dm 29 (GPU 1 작업자): ~1.0, 정확도 6개 완료 + 진행 중 ≈ 2.2 → 지금까지 약 4 GPU-h (예산 24).

### 다음 호출이 할 일
1. GPU 0·5 작업자(`code/acc128.sh`, 큐 `p3b/queue.txt`) 12개 완료 확인 → gs15에서 `docker exec aqrl_main bash -c "cd /SSD/actquant_rloop/E-0128/p3b && python3 ../code/ana128acc.py"` → `acc_dp.md`를 `results/p3b/`로 복사해 위 표를 3 seed로 교체.
2. cap 192 비교 칸 K3-fp32 / K3-S20 / PK432-S20 (3 seed, run125 같은 경로로)와, 경로 차이 확인용으로 K3-S20@128 (같은 경로) 몇 개를 같은 `acc128.sh` 형식(다른 `--kv` 인자)으로 추가.
3. 슬롯: GPU 1 작업자는 idle-exit로 곧 종료(GPU 1 해방). Slurm RTXPro6000 known-answer는 하지 않았습니다(gs15 GPU만 사용).

### 호출 기록
- 2026-12-15 exec_p3b continuation 2 (sonnet): 새 파일 `code/{acc128.sh, ana128acc.py, dom128.py, dom128h.py, dm128.py, env128a.sh, env128as.sh}`, `results/{costs_v1.npz, dp/v1/, p3b/}`. gs15: `run_p3/cells`(+fp 34 + dm 29), `code125/`(E-0125 코드 복사), `p3b/{acc,claims,logs,queue.txt}`. 처음 정확도 작업 12개는 `code/reservation.json` 경로 오류로 즉시 실패해 `--res`를 넣고 다시 실행했고, GPU 0에서 다른 사용자(66 GB)와 겹쳐 M128L16 k0가 OOM → 큐에 다시 넣음. 임시 파일: 로컬 없음.


**상태 (12-15 02:50, exec_p3b): `waiting_p2` — 평가기가 아직 정해지지 않아 GPU 실행은 하나도 하지 않았습니다 (0 GPU-h). 판정 없음.**

### 사실 (1) 평가기 선택 (단계 1): p2 보고가 이 호출 안에 나오지 않았습니다 (01:36 ~ 02:50 대기)
- p2 보고(`## probe p2`)와 fast128 통과 줄은 02:50까지 없습니다. p2는 그동안 fast128을 고치고 있었습니다(01:5x fid64를 p2가 직접 끔: fq125 커널이 상태 행 0(null 슬롯)을 건너뛰는 버그; 이후 tok24 → tok16 재시도 중).
- 아래 두 결과는 p2 gs15 `/SSD/actquant_rloop/E-0128/{seg64,tok16}`의 산출물을 내가 `ana_p2.py` 방식으로 다시 읽은 것입니다(p2의 판정이 아님).

| fast128 변형 | 비교 칸 | Spearman | Kendall | 칸당 같은 argmin | 비고 |
|---|---:|---:|---:|---|---|
| seg64 (chunk 경계 C=64, 120 trace) | 17 (E-0124 칸) | −0.074 | −0.082 | 96 / 128 / 160 모두 다름 | fast / 기준 비율 중앙값 0.25 (0.07–0.68) |
| tok16 (토큰 단위, strat 16 trace) | 16 | 0.053 | 0.093 | 128 다름, 160 같음, 96 다름 | 비율 중앙값 0.60 |

- **seg64는 통과 기준(Spearman ≥ 0.95)에 크게 못 미칩니다.** tok16의 낮은 수치는 기준의 문제도 큽니다: E-0124 L8K 칸 · K3-fp32 칸은 cap 때문에 8K 이후 KV 압축이 일어나는데 fast128은 압축 없는 정적 KV라서(p1 사실 2와 같은 이유) 같은 잣대가 아닙니다(K3-fp32 세 cap이 fast에서 모두 2.497e-4로 같음). cap 압축이 없는 L16K 칸끼리만 보면 tok16은 순서가 기준과 같습니다(M128 L16K 5개: 기준 0.787 < 0.819 < 0.819 < 0.925 < 1.32 ×1e-3, fast 0.564 < 0.582 < 0.598 < 0.746 < 1.036; M160 L16K 2개도 같음). 단 표본이 7개뿐이라 통과 근거가 아닙니다. 통과 여부는 p2 보고를 기다립니다.
- eval128 decode replay로 바꾸는 길은 예산이 안 됩니다: 측정 속도 8 trace(67K 토큰) 190–210 s / 플랜(`ref8`). 단위 플랜 513개 × 8 trace = 약 28 GPU-h, strat40(토큰 0.33) ≈ 1,000 s / 플랜 × 513 ≈ 140 GPU-h (예산 24 GPU-h). fast128 tok16은 29–32 s / 플랜(16 trace) → 513개 ≈ 4.4 GPU-h. 그래서 fast128이 통과하지 않으면 513개 단위 비용은 이 예산으로 못 구하고, 단위 수를 줄이는 결정(예: 상태 그룹 96 → 대표만)이 따로 필요합니다.
- gs15 GPU: 이 호출 동안 3·6 제외 전부 다른 작업이 잡고 있었고 GPU 4·5·7이 02:13부터 가끔 비었으나 p2가 5를 계속 씀. 나는 GPU를 쓰지 않았습니다.

### 사실 (2) 준비해 둔 것 (CPU / 짧은 확인만, 단계 4 도구)
- `code/mkrun128.py`: DP 플랜 json(enc128: W, state_bits, f2, f3) → E-0124 러너 형식(`kv_<tag>.json` = `{W, avg}`, `plan_<tag>.pt` = GGA 플랜(E-0124 `plan124.joint`와 같은 구조, 층 이름 · 폭 w는 `calib118.pt`)) + `runs.json`(`--state J<tag> --s32 --state-bytes`, 전부 fp32이면 `--state fp32`). **바이트 장부 확인을 내장**: 러너 상태 바이트(헤드 바이트 합 + 큐 768헤드 + 4×24)가 enc128 `f3 − SCR − CONV`와 같아야 하고 KV B/token Σ(32w+8)이 `f2`와 같아야 멈추지 않음. gs15 aqrl_main에서 DP v0 플랜 2개로 실행: `ledger_ok: true` 2 / 2 (KV 4608 B/tok; f3 14,553,184 / 9,093,216).
- 단위 플랜 513개(`unit128.py mk`)를 gs15 `/SSD/actquant_rloop/E-0128/run_p3/inbox`에 올려 두었습니다(base 1 + KV 32 + 상태 480). 시험용 `p3b/`(플랜 46개 + mkrun128.py)도 gs15에 있습니다.
- 정확도 실행은 E-0124 `acc124.sh`와 같되 `E125_FQ=1 python -u code/run125.py`(E-0125 빠른 경로)로 바꿉니다(`--cap 16384 --items items/pilot118.json --k <seed> --max-seqs 128 --util 0.85`). 비교 칸 K3-fp32 / S20 / S30 / PK는 E-0121 p1 / p1d `pu_*.jsonl`(cap 96 / 128 / 160만 있음; **cap 192는 E-0121에 없어서** 192 칸은 같은 cap의 비교 칸을 새로 돌려야 함). 이 줄들은 아직 실행하지 않았습니다.

### 다음 호출이 할 일 (순서)
1. p2 보고 또는 jobs.jsonl 통과 줄 확인. 통과 → 아래 2. 실패 / 변형 확정 못 함 → 단위 수 줄이기 결정(예: 상태 헤드그룹당 폭 2·6만 측정 + 나머지 보간)을 PI에게 기록(D-052, 기다리지 않음)하고 같은 평가기 하나로 진행.
2. `R=/SSD/actquant_rloop/E-0128/run_p3`에서 fast128 한 모델 연속 실행으로 513개(`--inbox $R/inbox --out $R/cells`, p2의 최종 인자) → `unit128.py col` → `dp128.py --costs results/costs_v1.npz --out results/dp/v1` → 20–30개 front 점 재측정 → `addit128.py` → `mkrun128.py` → run125 정확도(120 item × 3 seed).
3. 예상 GPU-h(fast128 tok16 기준): 단위 4.4 + 가법성 ~0.4 + 정확도 4 plan × 3 seed × ~0.5 ≈ 6 + 비교 칸 192 ≈ 1.5 → 약 12 GPU-h(예산 24 안).

### 호출 기록
- 2026-12-15 exec_p3b (sonnet): 새 파일 `code/mkrun128.py`. gs15에 `run_p3/inbox`(513 플랜), `p3b/`. GPU-h 0. 임시 파일은 정리함.

## probe p2

**상태 (12-15 03:5x, exec_p2 continuation 2): `running_waiting_gpu` — D-108 기준(정확도 기준 충실도)의 통과 / 실패는 아직 판정하지 않습니다.** 이 호출에서 새로 끝난 GPU 결과는 없습니다(GPU-h 0.0x: 시작 직후 죽은 작업 3개뿐).

### 사실 (1) 이전 호출에서 나온 수치 (D-108 이전에 만든 것; decode replay 기준이라 통과 근거로 쓰지 않음)
- `results/p2/ana8.json` (21개 플랜 중 12개 비교, sub8 = 8 trace, 기준 = `ref8` decode replay 값):

| 변형 | Spearman | Kendall | fast/기준 비율 중앙값 (최소–최대) | 플랜당 초 (중앙값, 최소–최대) |
|---|---|---|---|---|
| 토큰 단위 전체 (`--W 100000`) | 0.979 | 0.939 | 1.004 (0.60–1.28) | 21.4 (2.2–29.0) |
| hybrid 1024 (chunk 경계 C=64 + 마지막 1024 토큰만 토큰 단위) | 0.958 | 0.879 | 0.675 (0.33–1.04) | 5.3 (2.2–8.7) |
- `results/p2/ana_seg64.json`: chunk 경계 C=64 (120 trace)는 E-0124 칸 17개에서 Spearman −0.074 → 실패(p3b 보고와 같은 수치). seg64 단독은 쓸 수 없습니다.
- `ref8` decode replay 기준 비교는 D-108로 더 늘리지 않습니다(ref8b는 PI가 종료).

### 사실 (2) D-108 기준의 한계 (코드와 표를 읽고 확인한 것)
- fast128은 **정적 KV 폭표 + 압축(퇴출) 없음**입니다. 정확도가 있는 칸 중 fast128로 표현되는 것은 E-0121 K3-fp32 / K3-S20 / Kmix / JNT 계열(PK·SPK는 진행형 스케줄이라 불가)뿐이고, 이 칸들은 cap 96 / 128 / 160에서 퇴출 행이 65–324 / 360개 있습니다(`E-0121 p1d_vs_p5.md`). fast128의 K3-fp32는 cap과 무관하게 한 값이라 cap별 순위를 줄 수 없습니다.
- E-0118 p6 저장값 last512(Spearman −0.947, 41칸)는 PK / S-x 스케줄(진행형 KV)과 cap 퇴출 칸이어서 fast128로 같은 칸을 재현하지 못합니다. 퇴출이 없는 칸(PK@192 등)만 비교 가능한데 PK는 표현 불가입니다.
- 따라서 "정확도와의 Spearman이 −0.947 − 0.05 이상"을 줄 수 있는 칸 집합은 E-0124 acc-p2(4개 플랜 × seed 3, `E-0124-acc-p2`, ETA 12-15 09:00) 결과가 나온 뒤에야 만들 수 있고, 그것도 플랜이 4개뿐이라 Spearman은 약합니다. 이 한계를 PI가 알아야 합니다. (판정 아님)

### 사실 (3) 이 호출의 실행 (E-0128-p2-tok32: 토큰 단위, 32 trace, plans_p2 29개, 목적 = 초 / 플랜과 점수 표)
1. gs15에서 컨테이너 없이 실행 → 모델 파일이 root 전용이라 `PermissionError` (`aqrl_main`에서 `docker exec`로 실행해야 함).
2. `tok_p2.sh` 기본 `--gt 262144` → fast128 첫 forward에서 `cudaErrorIllegalAddress`(int32 overflow; 이전 기록대로 한 prefill step ≤ ~170K 토큰). `--gt 140000`으로 다시 실행.
3. 그 사이 gs15 GPU 1을 다른 작업이 76 GB로 잡아 `No available memory for the cache blocks`(util 0.6)로 종료. 이 시각 gs15 GPU는 0·1·5·7이 70 GB 이상, 2·4는 3.5 GB(기동 중), 3·6 제외.
- 결과 파일 없음(`tok32/` 비어 있음). 다른 실행은 시작하지 않았습니다.

### 다음 호출이 할 일 (정확한 명령)
- 빈 GPU(`tools/gs15/free_gpus.sh`, 3·6 제외) `G`가 있으면 gs15에서:
  `docker exec -d -e CUDA_VISIBLE_DEVICES=$G aqrl_main bash -c "cd /SSD/actquant_rloop/E-0128 && source code/env128g.sh && nohup bash code/tok_p2.sh 32 tok32 plans_p2 140000 > logs/p2_tok32.log 2>&1"`
  (플랜 29개, 32 trace, 모델 한 번 로드 후 루프; 끝나면 `ana_p2.py`는 decode 기준을 요구하므로 쓰지 말고, 칸 json의 `last512`와 `sec`를 E-0124 acc-p2 정확도 / K3-fp32 · K3-S20 정확도와 비교하는 스크립트를 새로 쓸 것).
- 통과하지 못하거나 칸이 모자라면 p2s(strided, 러너)가 다른 후보입니다. p1 탐색 전환은 아직 안내하지 않습니다(통과 전).

### 호출 기록
- 2026-12-15 exec_p2 (sonnet, continuation 2): 코드 변경 없음. gs15 작업 3개 실패(위), 임시 파일 없음. jobs.jsonl에 `E-0128-p2-tok32` launch 줄.

## probe p2s

**상태 (12-15 04:xx, exec_p2s): `waiting_queue` — 평가기는 만들어 8 trace로 시험했고, 120 trace 본 실행 5개는 Slurm RTXPro6000 큐에서 시작을 기다립니다. 충실도 결과와 판정은 아직 없습니다. 쓴 GPU-h ≈ 0.25(시험만).**

### 사실 (1) 만든 것 (`code/strided128_p2s.py`, 새 파일; search/나 다른 실험 코드는 고치지 않았음)
- 프로토콜 = search의 `eval_loss`(prefill_prompt + stride)를 vLLM 러너로 옮긴 것입니다. decode replay는 쓰지 않습니다(D-108). stride 1 실행도 없습니다.
  - 요청 하나 = 프롬프트 + A0 trace 전체, `max_tokens=1`. **chunked prefill의 chunk 크기는 `scheduler_config.long_prefill_token_threshold = stride`**로 정합니다(요청마다 엔진 단계당 정확히 stride 토큰, 예산 `max_num_batched_tokens` 65536 ≥ 120 × stride). trace-replay API는 쓰지 않았습니다(한 단계에 1 토큰뿐).
  - **프롬프트는 통째로 한 단계에 prefill**합니다(search의 `model(prompt_input)`와 같음). 스케줄러 `schedule()`을 감싸 첫 단계만 threshold 0, `Request.num_tokens` / `num_tokens_with_spec`를 그 호출 안에서만 n_in으로 보이게 했습니다. 시험 로그: step 1 = 732 토큰(8 trace 프롬프트), step 2부터 8 × 32 = 256 토큰. 비동기 스케줄링은 끕니다(`async_scheduling=False`; 켜면 chunk가 안 나뉨).
  - KV: vllm121 PK 경로(KIVI g128 + Hadamard, sched121 PK 진행 폭 스케줄)에 vllm111 `_kvq_prog`의 **chunk 이어붙임 판**을 넣었습니다: chunk가 덮는 [s, e)에서 group g < (e−1)//128 − 1 중 아직 안 코딩된 것을 코딩하고, 단계가 chunk 안에서 바뀌면 전부 새 폭으로 다시 코딩합니다(s = 0이면 vllm111과 같음). **SnapKV-D 압축은 끕니다**(LUT 무한대): 이 점수는 양자화만 잽니다. 칸마다 "실제 실행에서 압축이 일어났을 trace 수"(`n_trace_would_compact`)를 기록합니다.
  - 상태: fq125 제자리 fake quant(E125_FQ=1 경로). fq125의 `_forward_core` 래퍼가 prefill 행마다 매 forward 뒤 `apply_prefill`(GGA, PW 큐 비움)을 하므로 **매 chunk 뒤에 상태가 양자화**됩니다. 마지막 chunk가 1 토큰이면 fused decode 커널이 처리합니다. PK 칸은 plan_ALL32f(fp32 상태).
  - 점수: trace 마지막 512 위치의 hidden state를 `model.forward` 안에서 골라 로짓 → p6와 같은 JSD(teacher top-128 + 나머지, E-0118 p6 `teacher_A0.pt`). 행 배치는 러너의 `sort_batch_req_ids`를 감싸 받습니다. 모든 위치가 정확히 1번 써졌는지(`count_not_one`)와 선점(`preempted`)을 칸마다 검사합니다.
  - **한 모델에 칸 여러 개**: 칸(PK 임계값 T, fq125 플랜)을 프로세스 안에서 바꿉니다(모델 로드 140–190 s는 한 번).
- 분석: `code/ana_p2s.py <cells 루트>`(numpy만). p6 정확도·저장된 last512는 `results/p2s/p6_stored.json`(E-0118 ana118p6.json에서 뽑음). 칸 목록 `results/p2s/cells.txt` = p6의 SPK / ALL32f / PKref를 뺀 43칸 + A0 (정확도가 있는 칸 34).

### 사실 (2) 8 trace 시험 (`sub8.json`, gs15 GPU 0, RTX PRO 6000; `p2s/dev4`)
| 칸 | stride 128 last512 | stride 32 last512 | 비고 |
|---|---:|---:|---|
| A0 (양자화 없음) | 3.18e-5 | 3.60e-5 | **정답 검사: 0이 아님.** 같은 가중치·같은 trace인데 teacher는 decode 커널, 이쪽은 chunked prefill 커널이라 bf16 수치 차이가 남은 하한입니다. p6 PK@192(9.7e-5)보다 작습니다. |
| PK@128 | 5.91e-4 | 6.20e-4 | 8 trace 중 3개는 실제 실행에서 압축이 일어날 trace(여기서는 압축 없음) |
| S20@128 | 4.15e-4 | 4.54e-4 | |
- 모든 실행 `count_not_one` 0, 선점 0. 속도(8 trace, 68K 토큰): stride 32 칸당 15 s(425 단계), stride 128 칸당 4–10 s. 120 trace 속도는 본 실행에서 잽니다.
- 이 값은 판정 근거가 아닙니다(8 trace, 압축 없음이라 p6 저장값과도 같은 잣대가 아님).

### 사실 (3) 큐 상태 (이 호출 종료 시점)
- gs15 GPU는 0·1·2·4·5가 다른 작업, 3·6·7은 쓰지 않는 GPU였고(7만 비었으나 금지) 빈 GPU가 없어 Slurm RTXPro6000(gs15와 같은 RTX PRO 6000)에 5개를 냈습니다: 1785261(stride 128, 120 trace), 1785262(stride 32, 120 trace), 1785263(stride 8, strat40), 1785264(stride 16, strat40), 1785265(strat40 stride 128·32). 모두 PENDING(예상 시작 12-15 17:21). 충실도 비교는 gs15와 Slurm이 같은 GPU 종류라 가능합니다(dev 시험은 gs15, 본 실행은 Slurm).
- 예상 GPU-h: 칸 44개 × (128: ~40 s, 32: ~90 s, strat40 stride 8: ~80 s, 16: ~45 s) + 모델 로드 5 × 3 분 ≈ 4 GPU-h (예산 6 이내).

### 다음 호출이 할 일
1. 결과: Slurm 작업이 끝나면 `/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0128/p2s/{full128,full32,s40_8,s40_16,s40_128_32}/*.json`(칸별 json)이 생깁니다. `python3 code/ana_p2s.py /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0128/p2s > results/p2s/tables.md`.
2. 판정 규칙(사전 고정): 정확도 Spearman이 저장된 last512(−0.947, 같은 칸에서는 표가 같이 냄)보다 0.05 이내로 강하고(≤ −0.897) cap별 argmin이 측정된 최고 칸과 같은 가장 싼 stride를 고릅니다. 정확도와의 비교는 압축이 없는 칸(표의 "no-compaction cells")과 전체 칸을 둘 다 냅니다 — 압축이 있는 칸의 정확도에는 압축 손실이 들어 있어 양자화만 재는 이 점수와 같은 잣대가 아닙니다.
3. 통과하면 p3b / p3d의 fast128 자리에 쓸 명령(칸 = 플랜 하나 단위로 `--cells`에 넣는 현재 형태는 p6 칸 전용입니다. 단위 플랜(W, 상태 비트)을 받는 입력은 아직 없습니다 — KV 정적 폭 맵용 커널 `_kvq_mix`와 enc128 → fq125 플랜 변환을 이어붙여야 합니다):
   `python -u code/strided128_p2s.py --traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --cells <arm:M,...> --strides <stride> [--sub sub40.json] --out <dir>`
4. 통과하지 못하면 p3b/p3d의 단위 비용을 이 평가기로 구하지 않습니다(D-108: decode 대체 없음).

### 호출 기록
- 2026-12-15 exec_p2s (sonnet): 새 파일 `code/{strided128_p2s.py, ana_p2s.py}`, `results/p2s/{p6_stored.json, cells.txt}`. gs15 GPU 0 시험 1회(dev4, 2.4 분), Slurm 시험 3회(dev1 = schedule() 인자 오류, dev2 = chunk가 안 나뉨 확인, dev3 = 스케줄러 로그) ≈ 0.25 GPU-h. 임시 파일(scratchpad t/)은 정리함.

## probe p3f

**상태 (12-15, exec_p3f): `cpu_done_gpu_blocked` — 1단계(p3c 사실 확인)는 GPU 입력(σ, μ, F_h, ρ_l)이 없어 대용값으로만 했고, 2단계(전파 DP)는 가중치 g_l과 쌍 상호작용이 GPU 측정이라 못 했습니다. 3단계(측정)는 하지 않았습니다. 사용한 GPU-h 0. 판정 없음.**

### 사실 (1) GPU 상태
- gs15 GPU 1에 61 GB가 올라 있고(다른 사용자 프로세스, 사용률 0 %) 시작 때와 끝 때 모두 같았습니다. "fresh-free(<1 GB)" 확인을 통과하지 못해서 GPU 1을 쓰지 않았습니다. 0, 2–7은 규칙대로 건드리지 않았습니다. `results/p3f_picks.json`은 빈 picks로 써 두었습니다(p3e가 읽어도 추가되는 것 없음).

### 사실 (2) p3c: 닫힌 식 vs 측정 단위 비용 (CPU, `code/p3f_cpu.py`, `results/p3f/p3f_cpu.json`)
- **한계:** 식의 F_h(출력 기울기 에너지), σ, μ는 비벤치 2K 패스(GPU, `pieces_p3d.py`, 아직 없음)가 필요합니다. 그래서 여기서는 F = 1, σ² = 1, μ²/σ² ∈ {0 … 100}으로 두고 **ā(가중치의 A_log/dt_bias)만으로 만든 시간 인자** σ²(1−ā^{2T})/(1−ā²) + μ²((1−ā^T)/(1−ā))²를 헤드 8개 그룹으로 합쳐 측정 st[96, 폭]와 비교했습니다. 주의집중층 항 c_l(b,T)는 ρ_l(T)(A0 trace)가 없어 하지 않았습니다. 따라서 이것은 "식 전체 대 측정"이 아니라 "ā 항만"입니다.
- 폭별 순위상관(96 그룹, T = 16K, μ = 0): 16bit 0.19, 8bit 0.57, 6bit 0.86, 4bit 0.89, 2bit 0.90. T = 512도 거의 같음(0.18 / 0.57 / 0.86 / 0.89 / 0.90). μ²/σ²를 키우면 오히려 조금 낮아집니다(2bit 0.90 → 0.88). 16 · 8bit는 단위 비용이 잡음 수준(대부분 < 3e-6)이라 의미 있는 순위가 아닙니다.
- 같은 비용의 **그룹 순위(민감도 rank 0–3) 하나만의 Spearman은 −0.80 ~ −0.81 (4 · 2bit)** 으로 ā 항과 비슷합니다(그룹은 이미 민감도 순으로 나눠져 있음). 로그 비용의 분산 설명(R², 4bit): 층 + 그룹 순위 0.860, 거기에 ā(16K)를 더하면 0.869, ā만 0.759. 6bit 0.864 → 0.872, 2bit 0.904 → 0.915. 즉 ā 항은 층 · 순위가 이미 설명하는 것 위에 **+0.01 정도만 더합니다.**
- 폭 비(σ² 비는 그룹과 무관해야 함): 4→2bit 비용 비 중앙값 3.6 (10–90 % 1.3–21), 그룹 간 분산이 큽니다(식의 D(c)만으로는 설명 안 됨; F_h 차이 + 잡음). 8 · 6→4bit 비는 잡음 때문에 보고하지 않습니다.
- **34개 front 점 예측:** 닫힌 식은 F_h, σ가 없어 점 예측을 만들지 못했습니다 → "식이 가법 합보다 낫다"는 확인은 **못 했습니다**(GPU 2K 패스 후).

### 사실 (3) p3d 대용 (CPU): 측정된 63개 다중 단위 플랜(front 34 + dm 29)으로 본 비가법성
- 가법 합 대 측정 (측정 − base) 의 선형 적합은 기울기 1.69, leave-one-out 평균 |log 비| 0.364 (최대 1.87배), Spearman 0.9974. 단일 지수 p로 (측정 − base) = a·(Σ비용)^p를 맞추면 **p = 1.15에서 LOO 0.092**(p 1.0 → 0.364, 1.3 → 0.281, 1.5 → 0.575). 곧 비가법성의 큰 부분은 합의 **초선형 누적**(오차들이 합보다 크게 쌓임)이고, 이것은 합의 단조 변환이라 **DP 최적점을 바꾸지 않습니다**(min of monotone(Σ) = 같은 argmin).
- 깊이 구간별 가중치 w_b(2 · 4구간, p 1.0–1.5 격자)는 LOO 오차가 상수 가중치보다 **낫지 않았습니다** (p 1.15: 1구간 0.092, 2구간 0.137, 4구간 0.104). 4구간 w의 점추정은 (1.65, 0.60, 3.66, 0.0)으로 불안정합니다(플랜 63개, 모수 4개 + p). → 깊이 가중 DP가 가법 DP와 다른 front를 낸다는 증거가 **현재 데이터로는 없습니다.**
- 참고(지지되지 않는 민감도 시험, 측정 안 함): 위 4구간 w를 DP에 그대로 넣으면 캡 96/128/160/192 MB의 선택이 각각 46/37/53/30개 그룹에서 달라지고(마지막 구간 w = 0.05로 바닥을 주면 44/38/40/6개), 후단 층에 상태 2bit를 몰아줍니다. 이는 w_4 ≈ 0이라는 불안정한 점추정의 결과라 측정 후보로 올리지 않았습니다.
- 그림자 측: 측정/(base + 가법합) 중앙값 0.98, 10분위 0.94–1.06 → 위 선형 적합의 기울기 1.69는 합산한 단위 비용이 base 위로 쌓이는 모양이지 한쪽 끝의 편향이 아닙니다(p3b의 "싼 쪽 최대 1.7배"는 base를 뺀 비교였음).

### 판단에 필요한 것 / 다음 호출
1. GPU 1 해방(<1 GB) 시: (a) `pieces_p3d.py` 작성 + 2K 패스 → σ, μ, F_h, ρ_l; (b) 32개 층 gain g_l(같은 층 두 폭으로 선형성 확인), 쌍 6–10개; (c) `python3 code/dpprop128.py --costs results/costs_v1.npz --gains gains.npz [--pairs pairs.npz] --out results/dp/prop`; (d) 달라진 캡 선택만 fast128 token-level로 측정(≤ 1 GPU-h) → 이기면 `results/p3f_picks.json`.
2. 그때까지 DP front 선택은 v1 가법 front와 같다고 보는 것이 데이터와 맞습니다(깊이 가중 증거 없음, 초선형 누적은 argmin을 못 바꿈). 교차항(KV × 상태, 헤드 × 헤드)만은 이 63점으로 검정할 수 없고 쌍 측정이 필요합니다.
- D-108 준수: decode replay 없음.

### 호출 기록
- 2026-12-15 exec_p3f (sonnet): 새 파일 `code/p3f_cpu.py`, `results/p3f/p3f_cpu.json`, `results/p3f_picks.json`(빈 picks). gs15에서 `p3d/abar.npz` 하나만 읽어 옴(scratchpad). GPU 사용 없음.

## probe p2u

**상태 (12-15, exec_p2u): `running` — p2s 120 trace 본 실행을 gs15 GPU 2에서 시작했고(full128 실행 중, 칸 json이 쌓이는 중), 나머지 4개는 같은 GPU 2에서 순차 체인으로 대기합니다. 충실도 결과·판정은 아직 없습니다.**

### 사실
- GPU 2 fresh-free 확인(프로세스 없음, 0 MiB) 후 `p2u-full128` 시작(`code/job128.sh`, 명령 = p2s의 정확한 명령, 칸 44개 `results/p2s/cells.txt`, `--strides 128`, out `p2s/full128`). 칸당 약 42 s → 약 31 분 예상. 시험 로그에 선점 0·`bad 0`.
- Slurm 대기 작업 1785261–1785265(전부 PENDING이었음)을 정확한 id로 scancel 했습니다. 다른 작업은 건드리지 않았습니다.
- GPU 4는 쓰지 않았습니다: `p3g-pairs`가 gpu 4에서 started 됐고 end 줄이 아직 없습니다(nvidia-smi는 비어 보였지만 규칙대로 대기).
- 체인 `code/chain_p2u.sh`(gs15 aqrl_main, 로그 `logs/chain_p2u.log`): full128 end 줄을 기다린 뒤, 각 실행 직전 GPU 2 < 1 GiB 확인 후 순서대로 full32(`--strides 32`), s40_8(`--sub sub40.json --strides 8`), s40_16(`--strides 16`), s40_128_32(`--strides 128,32`). 예상 총 ≈ 3 h GPU 2 (예산 5 GPU-h 이내). 각 실행의 launch/end는 gs15 `jobs_gs15.jsonl`의 `p2u-<이름>` 줄.

### 다음 호출이 할 일
1. gs15 `jobs_gs15.jsonl`에서 `p2u-*` end 줄(rc 0) 확인; 결과는 gs15 `/SSD/actquant_rloop/E-0128/p2s/{full128,full32,s40_8,s40_16,s40_128_32}/*.json`. 필요하면 p3g 종료 후 GPU 4(fresh-free)에서 남은 실행을 나눠 돌림.
2. 결과를 `/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0128/p2s/`로 복사 후 `python3 code/ana_p2s.py <root> > results/p2s/tables.md`.
3. p2s의 사전 고정 판정 규칙(Spearman ≤ −0.897, cap별 argmin 일치, 가장 싼 stride)으로 verdict 줄 작성; 정확도 Spearman(전체/압축 없는 칸), cap별 argmin, p6 last512 Spearman, stride별 s/plan 보고.
- D-108 준수: decode replay 없음.

### 호출 기록
- 2026-12-15 exec_p2u (sonnet): 코드 변경 없음(`code/chain_p2u.sh`만 gs15에 추가). Slurm 5개 취소. 사용 GPU-h ≈ 0.1(진행 중).

## probe p3g

**상태 (12-15, exec_p3g): `done` — 닫힌 식은 가법 측정 단위 비용보다 나쁘고(front·dm 63개 예측 LOO 0.84 대 0.36), 쌍 상호작용 25개는 상태 × 상태 · KV × KV에서 +7–30 %(양, 초가법)이고 KV × 상태는 ≈ 0이지만, 이 상호작용을 넣은 DP 선택은 바뀐 3개 캡 모두에서 fast128 측정이 더 나빠서 `results/p3f_picks.json`은 비어 있습니다. 사용한 GPU-h ≈ 0.25 (gs15 GPU 4만).**

### 사실 (1) 2K 패스 (`code/pieces_p3d.py`, `results/p3g/pieces.npz`)
- HF fp32 + autograd, trace 4개(24, 21, 1, 17)의 마지막 2048 토큰, L = 모델이 뽑은 토큰의 −log p (마지막 512 위치, Fisher). F_h = o_t(순환 읽기 출력)의 기울기 에너지 평균(마지막 512 위치), σ², μ = 상태 원소의 분산 · 평균(16 토큰마다, 시간 평균), ā = exp(평균 g). 어텐션층: F_K, F_V = 키 · 값 기울기 에너지, D_K(b), D_V(b) = 단순 KIVI형 fake-quant 오차(Hadamard 없음), ρ_l = 양자화된 키 질량(2 그룹 이전)을 **16개 벤치 trace 전체 길이(최대 2만 토큰)의 마지막 512 위치**에서 구함(평균 0.53–0.72). 총 56 초.
- 한계: σ, μ는 "상태 원소 통계"를 주입 오차의 대용으로 쓴 것(양자화 단계 ∝ 범위 가정). 4 trace · 512 위치뿐이라 F_h 잡음이 큽니다(재현 확인 안 함).

### 사실 (2) 닫힌 식 대 측정 단위 비용 (`code/ana_p3g_a.py`, `results/p3g/ana_a.json`)
| 상태 96 그룹 (T = 16K) | Spearman 4bit / 2bit | log R² 단독 4 / 2bit | 층 + 순위 R² → + 식 |
|---|---|---|---|
| F(σ²S₂ + μ²M₂) | 0.893 / 0.885 | 0.72 / 0.75 | 0.860 → 0.860 / 0.904 → 0.907 |
| F σ² S₂ (μ 없음) | 0.898 / 0.889 | 0.75 / 0.79 | 0.860 → 0.860 / 0.904 → 0.909 |
| F만 | 0.08 / 0.06 | 0.02 | – |
| Fσ² (시간 인자 없음) | 0.65 / 0.66 | 0.40 / 0.38 | – |
| 시간 인자 σ²S₂ + μ²M₂ (F 없음) | 0.68 / 0.68 | 0.46 / 0.45 | 0.860 → 0.860 / 0.904 → 0.918 |
- p3f의 ā만 버전(2bit 0.90)과 거의 같습니다: F_h를 넣어도 순위 상관은 오르지 않았고(0.89), 층 + 그룹 순위가 이미 설명하는 것 위에 **+0.00–0.005 R²만** 더합니다. 시간 인자(ā)가 핵심이고 F_h 단독은 쓸모없음. μ 항은 도움이 되지 않았습니다(없는 쪽이 조금 더 좋음).
- **KV는 실패**: 3bit Spearman 0.09, 2bit 0.17 (층만 쓰면 0.21 / 0.22); 측정은 V/K 비용 비 ≈ 0.5(V가 더 싸다)인데 식은 1.3(V가 더 비쌈)을 냅니다. ρ를 빼도 같음. 식의 D(b)가 Hadamard 없는 단순 양자화라 실제 코덱과 달라 K · V 순서를 못 맞춘 것으로 보이지만 확인하지 않았습니다.
- **63개 다중 단위 플랜 (front 34 + dm 29) 예측** (LOO, 같은 프로토콜, 폭마다 상수 한 개를 중앙값 비로 보정):

| 단위 비용 | p = 1.0 평균 |log 비| / 최대 비 | p = 1.15 | Spearman |
|---|---|---|---|
| 측정 가법합 | 0.364 / 1.87× | 0.091 / 1.28× | 0.997 |
| 닫힌 식 가법합 | 0.84 / 5.3× | 0.62 / 3.7× | 0.69 |
| 둘의 평균 | 0.82 / 5.1× | 0.59 / 3.3× | 0.74 |
- **답: 닫힌 식은 34개 front 점(+dm 29)을 가법 측정합보다 잘 예측하지 못합니다 — 훨씬 나쁩니다.** p3b에서 "싼 쪽 최대 1.7배"는 단위 비용 가법성의 문제이고, 식(역시 헤드별 가법)은 그것을 고치지 못합니다(식은 KV를 못 맞추고 상태는 순위만 맞음).

### 사실 (3) 쌍 측정 (fast128 tok16, 같은 평가기; `code/pairs_p3g.py`, `results/p3g/{pairs.json, cells_pairs/}`)
- 25쌍(가장 비싼 단위 사이; 모두 2bit 상태 / 2bit KV, 한 쌍만 상태 4bit) + 반복 3개. 상호작용 I = 쌍 − (단일 a + 단일 b) (각각 base 뺌), 정규화 c = I / (√c_a √c_b).
- 반복: base · KV 단일은 비트 단위로 같고, 상태 단일(st44 2bit)은 7.20e-4 → 7.53e-4 (+4.6 %, 배치 의존 잡음). 상호작용이 이보다 작으면 의미 없음.

| 종류 | n | I / 합 (범위) | 정규화 c 중앙값 |
|---|---|---|---|
| KV × 상태 | 9 | −16 % … +6 % (8개는 |I| ≤ 4 %) | −0.04 (거의 0; 이상치 1개: KV8 × 층 0 상태 그룹 1, −16 %) |
| 상태 × 상태 같은 층 | 7 | +7 … +29 % (중앙 +10 %) | +0.25 |
| 상태 × 상태 다른 층 | 5 | −15 … +20 % | +0.32 (한 쌍 −0.32: 층 0 그룹 1 포함) |
| KV × KV 같은 층(K, V) | 3 | +9 … +18 % | +0.30 |
| KV × KV 다른 층 | 1 | +1 % | 0.03 |
- 즉 **KV × 상태 교차항은 없다(잡음 이내)**; 상태 끼리 · KV 끼리 오류는 초가법(+10 % 정도, 큰 단위 쌍에서). 층 0의 상태(비용이 1e-2로 이상치)가 들어간 쌍만 음수 쪽으로 튑니다.
- **큰 교차항이 DP 선택을 바꾸나?** `code/ana_p3g_b.py`: 위 종류별 c를 모든 쌍에 적용(조밀 C)하고 캡마다 감쇠 최선응답으로 재선형화한 DP (g_l = 1: 층 이득은 측정하지 않았음 — p3g 지시 범위 밖). 가법 DP 선택과 비교:

| 캡 (L) | 달라진 그룹 | 가법 선택 JSD | 교차항 선택 JSD | 측정 승자 |
|---|---|---|---|---|
| 96 MB (8K) | 41 / 112 | **1.73e-4** | 2.44e-4 (2×C: 2.77e-4) | 가법 |
| 128 (16K) | 39 | **4.84e-4** | 7.09e-4 (2×C 같음) | 가법 |
| 160 (16K) | 30 | **1.77e-4** | 1.88e-4 (2×C: 1.98e-4) | 가법 |
| 192 (16K) | 0 | 9.06e-5 | 같은 플랜 | – |
  교차항 DP는 KV를 더 깎고(K 3.25 / V 2.88 대 3.75 / 3.25 @ 96) 상태를 fp32로 더 남기는 쪽으로 가는데, 측정은 더 나쁩니다(+6 … +47 %; 잡음 ≈ 5 %를 넘는 것은 96 · 128, 160은 +6 %로 잡음 수준).
- 이유(확인): 쌍에서 구한 조밀 C를 63개 플랜(독립 데이터)에 λ = 1로 넣으면 평균 |log 비| 1.24 (최대 12×)로 크게 과대예측하고(λ = 0은 0.16) 맞춘 λ ≈ 0.02입니다. 쌍 상호작용은 **가장 비싼 2bit 단위 쌍에서만** 측정되었고, 플랜 안의 수많은 싼 단위 사이로 같은 정규화 c를 확장한 것이 틀렸습니다. 초선형성은 (p3f에서 본) 합의 단조 변환 쪽이 데이터를 설명합니다(p = 1.15, LOO 0.09).

### 판단
- 닫힌 식(p3c)은 가법 단위 비용을 대체하지 못합니다: 상태는 순위 상관 ≈ 0.89 (측정 단위 비용을 쓰는 것이 낫고 식은 새 정보를 거의 더하지 않음), KV는 실패.
- 교차항(KV × 상태, 헤드 × 헤드)은 **측정되었고(25쌍) DP 선택을 바꾸지만(캡 96/128/160), 바뀐 선택은 모두 측정에서 더 나쁩니다.** 따라서 `results/p3f_picks.json`에 추가할 선택 없음(빈 picks, 상태 갱신). p3e 정확도 큐는 v1 가법 DP 선택 그대로.
- 못 한 것: 층 이득 g_l(32개 층 주입) 측정 — p3g 지시에 없었고 p3f 보고의 깊이 가중 증거는 이미 "없음"; 2K 패스 F_h는 4 trace · 반복 없음; 쌍은 대부분 2bit 단위(중간 폭 쌍 없음); 정확도(item 정확도) 비교 없음. D-108 준수: decode replay 없음.

### 호출 기록
- 2026-12-15 exec_p3g (sonnet): 새 파일 `code/{pieces_p3d.py, pairs_p3g.py, ana_p3g_a.py, ana_p3g_b.py}`, `results/p3g/*`, `results/p3f_picks.json`(빈 picks, 상태 갱신). gs15 GPU 4만 사용 (fresh-free 확인 후): 쌍 fast128 worker(254 s), 2K 패스(OOM 1회 후 재실행, 56 s), 선택 측정(511 s) ≈ 0.25 GPU-h. 첫 2K 패스는 같은 GPU의 vLLM worker(44 GB)와 겹쳐 OOM → worker 종료 후 재실행. 작업이 끝난 뒤 GPU 4는 0 MiB.
