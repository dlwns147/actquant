# E-0126 report

## probe p1 (2026-12-14, exec_p1, opus): packed 엔진 상태 step 프로파일 + fused 커널 + 혼합 상태 계획(fp32 head) 지원 — 판정 없음 (D3 도구 작업)
status: **running** (엔진 벤치 4개와 codec oracle 체인이 Slurm RTXPro6000 대기열에 있음; 끝나면 helper가 표를 아래 "helper 집계"에 붙임). 새 파일만 추가 (experiments/E-0126/code). E-0098 파일은 수정하지 않음. 생산 row 없음.

### 먼저 읽을 것
1. **상태 arm이 느린 이유는 메모리 왕복이 아니라 codec 연산 자체.**
   - exec_22 op 표 (S2 = U4 + GGA+PW, 512행, L0 2,048, graph off): step 126.9 ms 중 codec pass 1 42.8 ms + pass 2 26.6 ms = 69.4 ms (층당 2.89 ms), U4 attention 26.4 ms, weight mm 16.8 ms. K2 (fp32 상태)의 `_gdn1`은 35 ms/step (exec_19 U2 표).
   - 이번 call에 새로 만든 fused 커널(gdn126 `_stx`: (row, head)당 프로그램 1개, pass 1 + pass 2를 한 launch로, O′는 L2에 남는 scratch, 큐 항 A p_j는 head당 1번)은 engine98x의 `cls1`과 **모든 저장 byte와 o가 bitwise 동일**하지만 **빠르지 않음**: exec_15 dump(S5 layer 0)를 512행으로 늘려 층당 2.56 ms(cls1) vs 2.52 / 2.35 ms(fused, 두 번 측정). 128행에서는 오히려 느림(0.68 vs 0.74–0.81 ms; 프로그램 수가 1/4).
   - class별 (512행, ms per launch): 2-bit 10 head 0.56–0.62, 8-bit 12 head 0.89–1.02, 6-bit 4 head 0.58–0.66, 4-bit 1 head 0.12–0.15, fp16 pivot 5 head 0.09–0.12. pivot은 큐·GDN·PW를 다 하고 encode만 안 하는데 head당 0.018–0.023 ms. 즉 **비용의 대부분은 code decode + encode(나눗셈 3번, sub-byte packing)**.
   - 따라서 "launch 수 줄이기 / pass 합치기"는 거의 효과가 없었음 (−0 ~ −8 %).
2. **수치를 조금 바꾸는 두 변형이 효과가 있음** (gdn126 switch, 기본값 OFF):
   - **FQ**: 큐가 있는 head에서 논리 상태 S = O + Σ p_j v_jᵀ를 만들지 않고 Sᵀk = Oᵀk + Σ (p_j·k) v_j, Sᵀq도 같은 방식, o = a Sᵀq + δ (k·q). **저장 상태(codes, aux, 큐)는 cls1과 bitwise 동일** (3 step 연속, 512행). o만 덧셈 순서가 달라 step 1에 8.4M 값 중 192개가 bf16 1 ulp (최대 |Δ| 3.8e-6, |o| 최대 0.40), step 3에 64개 (최대 7e-12).
   - **FD**: encode의 원소별 IEEE 나눗셈 3개(x / r, y0 / c0, y0 / c)를 행/열 factor의 역수 곱으로 바꿈. 저장 codes가 달라짐: 3 step 후 codes 5,568 byte, aux 1,088 byte 차이 (전체 대비 비율과 code 거리 크기는 known oracle에서 측정 중).
   - 층당 ms (dump, 512행 / 128행): cls1 2.56 / 0.68, fused 2.35 / 0.74, FQ 2.10 / 0.65, FD 2.08 / 0.65, **FQ+FD 1.86 / 0.56**.
3. **계획 전체 codec 시간 (512행, 24 GDN 층 합, ms/step, RTX PRO 6000 Slurm n99; random codes, 빈 큐, layer 0 입력)**:

   | 계획 (width 분포 2/4/6/8/16/32) | cls1 | fused (bitwise) | FQ | FD | FQ+FD |
   |---|---|---|---|---|---|
   | S5 = gga_plan (356/154/160/66/32/0) | 71.3 | 67.7–68.5 | 58.1 | 60.8 | **52.1** |
   | S20 (8/36/95/279/331/19) | — (fp32 head 지원 안 함) | 46.0–50.8 | 43.2 | 41.8 | **39.3** |
   | S30 (0/2/15/102/491/158) | — | 29.5–33.3 | 28.9 | 28.1 | **27.5** |
   | J96L8 (70/125/221/233/119/0) | 77.2 | 68.8 | (k3 대기) | | |
   | J128L16 (106/168/202/211/81/0) | 78.4 | 68.2–70.6 | 60.9 | 62.2 | **55.7** |

   - exec_22 engine98x 안에서 측정한 S2 codec 69.4 ms/step과 cls1 S5 71.3 ms가 맞음 → 이 bench가 엔진 안 비용을 대표함.
   - **선형 투영 (측정 아님)**: K2S5 engine98x 116.4 ms/step (4,580 tok/s) − (71.3 − 52.1) = 97 ms → 약 5,280 tok/s. **6,000 bar에는 못 미침.** 6,000은 512행에서 step ≤ 85 ms, 즉 codec ≤ 약 40 ms/step(층당 1.6 ms)이 필요.
   - fp32 head(폭 32)는 codec 일은 없지만 head-row당 64 KiB 읽기+쓰기라 2-bit head보다 싸지 않음 (S30 27.5 ms 중 상당 부분).
4. **엔진 확장 (engine98y, 엔진 안 측정은 대기 중)**:
   - engine98x를 import하고 PW 상태 행의 step을 gdn126으로 교체 (E126_FQ / E126_FD / E126_ONE / E126_NW switch).
   - 상태 계획 파일을 env E126_SPLAN으로 지정 (plan118/plan121 형식, 폭 {2,4,6,8,16,32}). arms126: S20 / S30 (U4 KV), K3S20 / K3S30 (U3), K2S20 (U2), SJ128L16 / SJ96L8 (joint 계획의 **상태 부분만**, KV는 U4).
   - 폭 32 head = aux 행 안에 fp32 그대로 저장 (codec 일 없음). prompt 끝 상태는 statecodecs.fit_codes를 감싸 그 head를 반올림하지 않은 fp32로 통과시킴 (= vLLM s32_118의 shadow = vLLM 자체 fp32 prompt 끝 상태). 큐 항목은 0으로 유지.
   - **KV 유닛별 폭 {2,3,4} (Kmix / joint 맵)과 PK432 진행형 스케줄은 아직 없음.** engine98t arena는 행별 META (wk, wv, T)로 층 안 모든 KV head가 같은 폭이라, head별 폭은 arena offset 표와 `_ktv` / `_vtv` / pack 커널 변경이 필요 (다음 call).
5. **Acceptance (codec oracle, 부분 결과; H200 n125 개발 실행 E-0126-p1-knownhp, 2 items × 128 tokens, MF 128, base 수치 = FQ / FD OFF).**
   방법: 매 GDN 호출에서 (a) 폭 32가 없는 층: engine98x cls1을 store 복제본에 돌려 같은 입력으로 bitwise 비교, (b) 커널 자신의 O′(CHK=1: 2-bit head도 X에 기록)에 statecodecs.fit_codes를 다시 적용해 저장 codes(torch decode)와 비교, fp32 head는 같은 입력의 torch fp32 GDN step과 비교.

   | arm | GDN 호출 | (a) vs engine98x cls1: codes / aux / 큐 byte 차이, o 차이 | (b) 양자화 head: 값 차이 / head-row 차이 / 최대 code step | fp32 head: 값 차이 / 최대 \|Δ\| (기준 최대) |
   |---|---|---|---|---|
   | S5 | 3,048 | **0 / 0 / 0, 0** (3,048 호출, codes 1.46 GB) | 395,620 / 3.06G (0.013 %), 3,222 / 186,944 (1.7 %), 2.0 | 없음 |
   | K2S5 | 3,048 | **0 / 0 / 0, 0** | S5와 같은 수 (128 토큰 + 짧은 prompt는 KV g128 group이 아직 코딩되지 않는 길이라 U4 / U2가 같은 입력을 줌) | 없음 |
   | S20 | 3,048 | **0 / 0 / 0, 0** (fp32 head 없는 1,651 호출) | 209,642 / 1.74G (0.012 %), 1,184 / 106,172 (1.1 %), 2.0 | 20.6M / 79.1M, **4.8e-7** (2.57) |

   - (a): 새 커널의 저장 상태와 o는 E-0098 exec_22에서 받아들여진 경로의 커널(cls1)과 같은 입력에서 byte 단위로 같음.
   - (b) 양자화 head의 차이는 exec_19 / exec_22와 같은 종류(torch 축소 순서 차이; exec_22 K2S5 2.3 % head, 최대 2.0 step).
   - fp32 head: 차이는 fp32 반올림 수준(상대 약 2e-7, 축소 순서).
   - 생성 텍스트 앞부분은 정상 (S5 / K2S5 / S20 같은 문장으로 시작).
   - 나머지 (K3S20, S30, K2S5 FQ, K2S5 FQ+FD)와 RTXPro6000 실행 E-0126-p1-known은 진행 / 대기 중 → helper 집계.
   - **top-1 ≥ 98 % vs vLLM fake-quant arm (8,192 step)은 돌리지 않음**: S20 / S30 / K3S20 / joint 계획의 vLLM teacher-forced 기준 토큰 파일이 아직 없음 (vllm121 + s32_118 경로로 만들어야 함). FQ / FD는 이 top-1 없이는 채택 불가.

### 작업 (Slurm, E-0126/jobs.jsonl)
| run id | GPU | 내용 | 상태 (작성 시점) |
|---|---|---|---|
| E-0126-p1-k1rtx | RTXPro6000 n99 | bench126: eq fused vs cls1, ms, 계획별 ms | done (206 s) |
| E-0126-p1-k1hp | hp | 같은 것 | 취소 (rtx가 먼저 시작) |
| E-0126-p1-k2rtx | RTXPro6000 n99 | bench126b: FQ / FD 변형 eq + ms + 계획별 ms | done (약 10 min) |
| E-0126-p1-k3rtx | RTXPro6000 | bench126b: 한 launch(_sta) 변형 | pending |
| E-0126-p1-known | RTXPro6000 | codec oracle 체인 (위 4.) | pending |
| E-0126-p1-knownhp | H200 n125 | 같은 체인 (개발용) | running (S5 / K2S5 / S20 끝) |
| E-0126-p1-b-{K2S5-fqfd, K2S5-base, S20-fqfd, K3S20-fqfd} | RTXPro6000 | run126 600-s window bench (512 items, cap 16,384, MF 512, 맞지 않으면 자동 축소) | pending |
| E-0126-p1-helper | login node nohup | 위 8개 Slurm 작업이 끝나면 /data-store1/.../E-0126/{p1,p1h,bench126*.json} → results/p1, results/p1/summary.md, 이 파일 끝에 표 추가 | running |

- RTXPro6000 pool (n98, n99)은 다른 사용자 작업과 E-0123의 3일짜리 4개가 앞에 있어 대기가 길 수 있음.
- gs15는 쓰지 않음: < 1 GB인 GPU가 7번뿐이고 7번은 E-0122 우선.

### GPU-h
- 사용 (작성 시점): k1rtx 0.06 h, k2rtx 0.04 h (끝 시각 기준), knownhp 약 0.3 h 진행 중. 제출분 전부 끝나면 약 2 h 예상 (예산 20 h).

### 다음 call
1. helper 집계 읽기: 엔진 안 K2S5 base / FQ+FD tok/s, S20 / K3S20 FQ+FD tok/s, oracle (특히 FD의 code 차이 크기, fp32 head 차이).
2. 6,000까지 남은 것 (K2S5 기준 ~12 ms/step): (i) 4/6-bit decode의 byte gather와 sub-byte pack (class별 표에서 head당 가장 비쌈), (ii) 한 launch(_sta) 결과 반영, (iii) MF > 512 (K2S5는 512행에서 62.9 GiB).
3. KV 유닛별 폭 {2,3,4} + PK432: engine98t arena에 head별 offset/폭 표.
4. top-1 기준: S20 / K3S20 등 vLLM fake-quant teacher-forced 기준 파일 생성 후 acc15식 비교.

### 파일 (code/)
gdn126.py (`_stx` class launch, `_sta` 한 launch, `_head`, `_enc_d`, `Lay`), bench126.py, bench126b.py, engine98y.py, arms126.py, test126.py, run126.py, sum126.py, helper126.sh, slurm126.sbatch, sjob126.sh.
- 결과: results/p1/bench126_*.json, bench126b_rtx.json (커널 bench; `python3 code/sum126.py results/p1`), results/logs/E-0126-p1-*.log. 엔진 결과는 helper가 results/p1/{p1,p1h}에 복사.

## Calls (exec_p1)
- 2026-12-14 exec_p1: 새 코드 11개, Slurm 작업 9개 제출 (1개 취소), helper 1개.
- 프로젝트 밖: /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0126 (dump 사본 first.pt 79 MB, 결과 json), gs15 /SSD/actquant_rloop/E-0126 (빈 디렉터리만 만듦).

## Cleanup (exec_p1)
- 임시 파일 없음. dump 사본(first.pt)은 커널 bench 재실행용으로 남김.
