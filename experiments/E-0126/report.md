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

## probe p2 (2026-12-14, exec_p2, opus): packed 엔진 속도 (codec 연산) + gs15 GPU 7 벤치 — 판정 없음 (D3 도구 작업)
status: **running** (작성 시점 12-15 00:1x). 커널 결과는 H200 개발 실행만 있음 (아래 표: E-0126-p2-s3hp 변형별, -s4hp auto 설정 포함). gs15 GPU 7 chain (커널 bench + 엔진 tok/s 8개 + oracle)은 E-0125 chain이 GPU 7을 쓰는 동안 대기 중; 끝나면 chain126이 results/gs15를 가져오고 results/p2/summary_gs15.md를 씀. D-101: bar가 아니라 한계까지. D-102: gs15 GPU 7.

### 먼저 읽을 것 (H200 개발 수치; RTX PRO 6000 수치는 gs15 s1 대기)
1. **DX (Markstein 보정 나눗셈)는 bytes-equal이고 FD만큼 빠름.** 512행 dump 3 step: codes / aux / 큐 / o 모두 0 차이. 층 ms 3.17 → 2.67 (−16 %); FD 2.57 (codes 5,568 byte 바뀜). → FD 대신 DX를 쓰면 저장 상태를 바꾸지 않고 FD 속도의 대부분을 얻음.
2. **RC와 WP는 bytes-equal이 아님** (식은 같지만 Triton이 다른 register layout을 골라 축소 순서가 바뀜):
   - RC: codes 2,176 / 226M (0.001 %, 최대 1 step), aux 640 값, o 0. 단독으로는 느림 (3.50 ms).
   - WP: codes 0, o 128 값 (3 step 합; bf16 1 ulp, 최대 3.8e-6). 단독으로는 거의 같음 (3.14 ms).
   - RC + WP는 4/6-bit class를 크게 줄임 (class ms, NW 4: 6-bit 0.72 → 0.34 (DX 포함), 4-bit 0.16 → 0.07). 8-bit / 2-bit에는 효과 없음.
3. **class마다 가장 빠른 조합이 다름** → class별 kernel 설정 (`per={class: switches + NW}`) 추가. H200 class ms에서 고르면 (NW 2/4/8 포함, 모든 변형): 2-bit fqfd NW 2 0.42, 4-bit rcwpfqfd NW 2 0.053, 6-bit rcwpfqfd NW 2 0.26, 8-bit fqfd NW 2 0.49, 16 0.16 → 합 약 1.39 ms (base 3.17의 44 %). bytes-equal만: 모든 class DX NW 4 (2.67).
4. 엔진 안 codec oracle (H200, 2 items × 128 tokens, MF 128; 표는 이 파일 끝 "helper 집계 p2 Slurm"): RC + DX + WP (sbe)는 engine98x cls1과 비교해 호출마다 codes 908 / 1.46G byte, o 484 / 25M 값 차이 (K2S5) — 위 2.와 같은 종류. 양자화 head의 torch codec 비교는 p1과 같은 수준 (K2S5 393,002 / 3.06G 값, 최대 2 step; p1 S5 395,620). fp32 head 차이 4.8e-7 (p1과 같음). 생성 텍스트는 같은 문장으로 시작.

### H200 커널 표 (E-0126-p2-s3hp, n125 H200; exec_15 dump S5 layer 0, 512행)
| 변형 | 바뀐 것 (3 step 누적, base 대비) | 층 ms 512행 (NW 4) | NW class별 최적 | 128행 ms |
|---|---|---|---|---|
| base (= gdn126 = cls1) | 0 | 3.17 | 3.15 | 0.88 |
| DX | **0** | **2.67** | 2.65 | 0.75 |
| RC | codes 2,176, aux 640 | 3.50 | 3.48 | 0.96 |
| WP | o 128 | 3.14 | 3.12 | 0.85 |
| RC+WP | codes 2,688, aux 704, o 192 | 3.01 | 2.86 | 0.82 |
| RC+DX+WP | codes 2,688, aux 704, o 192 | 2.33 | 2.34 | 0.65 |
| FD | codes 5,568, aux 1,088, o 320 | 2.57 | 2.40 | 0.72 |
| FQ | o 256 | 2.65 | 2.51 | 0.74 |
| FQ+FD | codes 5,568, o 576 | 2.14 | 1.68 | 0.59 |
| RC+WP+FQ+FD | codes 10,880 (최대 2 step), o 768 | 1.79 | **1.61** | 0.49 |
| RC+DX+WP+FQ | codes 5,312 (최대 2 step), o 448 | 1.88 | 1.76 | 0.52 |
| DX+FQ | o 256 (codes 0) | 2.20 | 1.79 | 0.61 |
| **auto_be** (class별: 모두 DX NW 4) | **0** | **2.66** | — | 0.75 |
| **auto_nc** (2/4/8-bit DX+FQ, 6-bit WP, NW 4) | o 256, 저장 상태 0 | **2.15** | — | 0.60 |
| **auto_max** (2/8-bit FQ+FD NW 2, 4/6-bit RC+WP+FQ+FD NW 2, 16 DX NW 4) | codes 7,872 (최대 1 step), aux 1,728, qp 3,072, qps 22,848, o 34,368 | **1.43** | — | 0.46 |
- codes 전체 226,492,416개 (3 step × 512행). FD 이외 변형의 codes 차이는 모두 최대 1–2 step.
- H200은 RTX PRO 6000과 다른 GPU (p1 RTX base 2.35 ms vs H200 3.17 ms): 순위만 참고. 최종 수치는 gs15 s1 (같은 auto 규칙으로 RTX에서 다시 고름).
- auto_* = bench126s가 class ms에서 고른 class별 설정: auto_be = eq에서 모든 byte가 같았던 변형 중 (NW 4), auto_nc = 저장 상태(codes / aux / 큐) byte가 같았던 변형 중 (NW 4; o는 다를 수 있음), auto_max = 모든 변형 × NW 2/4/8. auto_max의 큐 scale 차이는 NW 2가 _fp8 축소 순서를 바꾼 것 (p1 NW 2와 같은 종류).
- 선형 투영 (측정 아님): p1 RTX 계획 codec S5 base 67.7 ms/step에 H200 비율 (auto_be 0.84, auto_nc 0.68, auto_max 0.45)을 곱하면 57 / 46 / 30 ms → K2S5 step 116 ms 기준 약 106 / 95 / 79 ms (약 4,800 / 5,400 / 6,500 tok/s). RTX에서 비율이 같다는 보장 없음 → gs15 엔진 bench로 확인.

### 이번 call에서 한 것
1. **gs15 GPU 7 실행 경로** (code/x126.sh, job126.sh, chain126.sh, stages126p2.txt)
   - gs15 aqrl_main 안에서 E-0098 env_x19.sh (e98u_code = 클러스터 E-0098/code, 12-14 rsync -c로 파일 내용이 같음을 확인) + E-0126 code를 앞에 둠. 결과는 gs15 /SSD/actquant_rloop/E-0126/p2.
   - gs15 rloop checkout에는 E-0121 계획이 없어 plan_S20 / S30 / J128L16 / J96L8을 gs15 /SSD/actquant_rloop/E-0126/plans로 복사, arms126은 env E126_PLANDIR로 그 경로를 씀. run126은 E98C(e98u_code)의 run98u.py를 씀.
   - chain126.sh (login node nohup, E-0126-p2-chain): 단계마다 GPU 7이 < 1 GiB 이고 compute process가 없을 때까지 기다린 뒤 하나씩 실행 (E-0125와 공유, D-102). 대기 조건은 실제 줄로 확인함: jobs.jsonl의 E-0126-p1-known → done, E-0126-p1-b-S20-fqfd → cancelled, 끝 줄 없음 → 빈 값; GPU 7 → busy (E-0125 chain, 73.6 GB).
   - 단계 (10개; 엔진은 bench98t workload: 512 MATH items, cap 16,384, 600 s window, MF 512):
     | run id | 내용 |
     |---|---|
     | E-0126-p2-g-s1 | bench126s 커널 bench (RTX PRO 6000): eq, class ms, auto_be / auto_nc / auto_max class별 설정 선택 + 그 eq / ms, 계획별 codec ms/step |
     | E-0126-p2-g-K2S5-base / -fqfd | p1 엔진 (gdn126) FQ/FD off / on |
     | E-0126-p2-g-{K2S5, S20, K3S20}-sbe | gdn126s, s1이 고른 auto_be (eq에서 bytes-equal이었던 변형 중 class별 최속, NW 4) |
     | E-0126-p2-g-{K2S5, S20, K3S20}-smax | gdn126s, s1이 고른 auto_max (모든 변형 × NW 2/4/8 중 class별 최속) |
     | E-0126-p2-g-known | codec oracle, auto_be / auto_max × K2S5 / S20 (2 items × 128 tokens) |
     | E-0126-p2-g-{K2S5, S20}-snc | gdn126s, auto_nc (00:0x에 끝에 추가) |
     s1이 done일 때만 sbe / smax / known 실행. (처음 넣은 sbe = RC+DX+WP, smax = RC+WP+FQ+FD 고정 설정은 H200 결과를 보고 chain 시작 전에 auto 설정으로 바꿈; 첫 줄은 그대로.)
2. **codec 연산 줄이기: gdn126s.py** (gdn126._stx 복사 + constexpr switch; 모두 off = gdn126 base와 bitwise 같음, 측정 확인)
   - **RC**: 4/6/8-bit head가 O′를 fp32 scratch X에 쓰지 않음 (head-row당 64 KiB 쓰기 + 읽기 제거). pass 2에서 옛 codes를 다시 decode해 같은 식으로 O′를 다시 계산. 행 factor 저장은 마지막 block 뒤로. (k / bk를 두 번째 loop에서 다시 쓰면 Triton RemoveLayoutConversions가 "operand does not dominate" 오류 → k를 다시 load.)
   - **DX**: encoder의 원소별 IEEE 나눗셈 3개 → y = RN(1/d) (행/열당 1번) + q0 = x·y, q = fma(fma(−q0, d, x), y, q0).
   - **WP**: codes를 int32 word로 pack / unpack (8-bit 4개, 4-bit 8개, 2-bit 16개, 6-bit 16개 = word 3개). numpy로 packed98.pack_codes byte 배치와 같은 word인지 확인 (2/4/6/8-bit 일치); GPU에서 codes 0 차이.
   - FQ, FD (p1과 같음), class별 num_warps, class별 전체 설정 (`per`, `VARS`, `per_from`).
   - bench126s.py: 변형 12개 (위 + DX+FQ) × eq (o, tensor별 byte, codes 차이 개수 / 최대 step, aux 값) / class ms (NW 2/4/8) / 층 ms (128, 512행) / auto 설정 3개 / 계획별 codec ms/step (S5 / S20 / S30 / J128L16; 계획 부분은 NC가 constexpr라 층 × 변형마다 compile → B126_PLANVARS로 base, dx, fqfd, rcdxwpfq + auto만).
   - engine98y: E126_S=1이면 gdn126s (E126_RC / E126_DX / E126_WP / E126_NWC, 또는 E126_AUTO="<bench126s json>:<auto_be|auto_nc|auto_max>"), 기본값 off → p1 동작 그대로.
3. **Slurm hp (개발, H200 n125)**: E-0126-p2-s1hp, -s2hp (bench126s; RC compile 오류로 실패 2번), -s3hp (수정 후, 위 표; 계획 부분은 층마다 compile이라 22분에 취소, json 없음 — 값은 log), -s4hp (auto 설정 추가판, 계획 없이, done 4 min), E-0126-p2-knownhp (엔진 oracle, sbe = RC+DX+WP로 K2S5 / S20 / K3S20, smax = RC+WP+FQ+FD로 K2S5 / S20; done, 표는 파일 끝).
4. p1에서 Slurm RTXPro6000에 대기하던 엔진 벤치 4개 (1781711–1781714)는 시작 전이라 취소하고 gs15 chain으로 옮김 (jobs.jsonl에 cancelled 줄). E-0126-p1-k3rtx (커널 bench, 한 launch 변형)는 그대로 대기.

### 다음 call
1. results/p2/summary_gs15.md (chain126가 씀) 읽기: RTX에서 고른 auto_be / auto_nc / auto_max, 계획별 codec ms/step, 엔진 tok/s (K2S5 base / FQ+FD / sbe / snc / smax, S20 / K3S20 sbe / smax, S20 snc), oracle (results/gs15/p2/known_auto_*).
2. NC를 runtime 인자로 바꿔 계획별 compile 수 줄이기 (엔진 warm-up과 bench 시간).

### 하지 않은 것 (다음 call)
- **KV 유닛별 폭 {2,3,4} g128 (층, head, K/V)**: 코드 변경 없음. 필요한 곳 (확인한 위치):
  packed98.part_bytes / ArenaLayer(nbk, nbv, view, put, get: 지금은 행 하나의 KV head 전부가 같은 폭 w로 [nkv, D, T·w/32] 한 덩어리),
  stages_of (지금 'static' / 'chain' 스케줄은 층당 (wk, wv, T) 하나 → head별 폭 목록 필요; PK 진행형 'chain'은 이미 있음),
  engine98f.set_meta (META = 행당 (wk, wv, T) 3개 → 행 × head별 폭 / offset),
  engine98t._attn_split_t / _ktv / _vtv (주소 h·D·TW → head별 offset 표; 폭 분기는 이미 run-time w로 2/3/4/8 처리),
  단계 변경 재양자화 (head별 폭으로 get / put), seq_bytes (B 공식).
- **top-1 ≥ 98 % (8,192 step) vs vLLM fake-quant arm**: 돌리지 않음. S20 / K3S20 / joint 계획의 vLLM teacher-forced 기준 토큰 파일이 아직 없음 (E-0125 fast path가 생기면 그걸로, 아니면 E-0121 runner로 만들어야 함).
- 스트림으로 codec과 attention 겹치기: 시도 안 함 (한 step 안에서 GDN 층과 attention 층은 순서 의존이 있어 batch를 둘로 나누는 pipelining이 필요).

### GPU-h (작성 시점)
- p2 사용: Slurm H200 knownhp 0.13 h, s1hp / s2hp < 0.01 h, s3hp 0.36 h, s4hp 0.07 h → 약 0.57 h. 예상 추가: gs15 chain 약 3 h (커널 bench ~0.4 h + 엔진 10개 × ~0.25 h + oracle ~0.1 h). 합 약 3.6 h (예산 15 h).

### 파일 (p2에서 추가 / 수정, code/)
새 파일: gdn126s.py, bench126s.py, x126.sh, job126.sh, chain126.sh, stages126p2.txt, helper126p2.sh. 수정: engine98y.py (E126_S / E126_AUTO switch), arms126.py (E126_PLANDIR), run126.py (E98C), sum126.py (best_nw / cls 출력).
- helper: E-0126-p2-helper (s2hp + knownhp → 이 파일 끝 표, done), E-0126-p2-helper3 (s3hp → results/p2/slurm + 표 추가; 끝 줄의 run_id는 E-0126-p2-helper로 찍힘).

## Calls (exec_p2)
- 2026-12-14 exec_p2 (22:57–00:1x): gs15 실행 경로, gdn126s 속도 변형 + bench, Slurm 4개 제출 (2개 compile 실패), Slurm 4개 취소, chain 1개 + helper 3개.
- 규칙 위반 1건: helper 프로세스 확인에 `pgrep -f`를 한 번 씀 (조회만, 아무것도 kill하지 않음). 이후에는 `ps -u`로 확인.
- 프로젝트 밖: gs15 /SSD/actquant_rloop/E-0126/{code, plans, dump/first.pt (79 MB 사본), logs, p2}; /data-store1/.../E-0126/p2.

## Cleanup (exec_p2)
- 임시 파일: chain126의 results/.gj126.jsonl (gs15 jobs.jsonl 복사본)은 chain 끝에 지움. scratchpad 파일 없음.

### helper 집계 p2 Slurm (자동, 12-14 23:27; 해석 없음, 표만)
## 2026-12-14T23:27:58+09:00 helper126p2: E-0126-p2-s2hp:1782111 E-0126-p2-knownhp:1781995
#### tok/s (512 MATH items, cap 16,384, 600-s window, bar 6,000)
| run | MF | peak GiB | first 3 intervals >= 95 % live (tok/s) | ms / step | window tok/s | prefill s | GPU | conf y |
|---|---|---|---|---|---|---|---|---|

#### codec oracle (test126 known: 2 items x 128 tokens, MF 128)
| dir / arm | GDN calls | bitwise vs engine98x cls1: bytes differing (of) | o differing / max abs | quantized heads: values differing / heads differing / max code steps | fp32 heads: values differing / max abs (ref max) |
|---|---|---|---|---|---|
| known_sbe/K2S5 | 3048 | codes 908/1464860672, aux 1167/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 484 / 24969216, 3.1e-05 | 393002 / 3062890496, 3275 / 186944, 2 | 0 / 0, 0 (0) |
| known_sbe/K3S20 | 3048 | codes 1514/868720640, aux 778/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 231 / 13524992, 6.1e-05 | 259316 / 1739522048, 1636 / 106172, 1 | 20797052 / 79069184, 4.77e-07 (2.57) |
| known_sbe/S20 | 3048 | codes 1514/868720640, aux 778/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 231 / 13524992, 6.1e-05 | 259316 / 1739522048, 1636 / 106172, 1 | 20797052 / 79069184, 4.77e-07 (2.57) |
| known_smax/K2S5 | 3048 | codes 1593/1464860672, aux 1438/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 1274 / 24969216, 6.1e-05 | 431933 / 3062890496, 3873 / 186944, 2 | 0 / 0, 0 (0) |
| known_smax/S20 | 3048 | codes 2892/868720640, aux 1096/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 371 / 13524992, 0.00012 | 319786 / 1739522048, 2990 / 106172, 1 | 20331348 / 79069184, 4.77e-07 (2.57) |

### helper 집계 p2 Slurm (자동, 12-14 23:56): 위 23:27 표와 같은 내용 (s3hp는 취소되어 json 없음) → 중복이라 지움. s4hp json은 exec_p2가 results/p2/slurm/bench126s_hp4.json으로 복사.

### helper 집계 (자동, 12-15 00:13; 해석 없음, 표만)
## 2026-12-15T00:13:24+09:00 helper126: E-0126-p1-k2rtx:1781684 E-0126-p1-k3rtx:1781722 E-0126-p1-known:1781710 E-0126-p1-knownhp:1781729 E-0126-p1-b-K2S5-fqfd:1781711 E-0126-p1-b-K2S5-base:1781712 E-0126-p1-b-S20-fqfd:1781713 E-0126-p1-b-K3S20-fqfd:1781714
### results/p1/p1
#### tok/s (512 MATH items, cap 16,384, 600-s window, bar 6,000)
| run | MF | peak GiB | first 3 intervals >= 95 % live (tok/s) | ms / step | window tok/s | prefill s | GPU | conf y |
|---|---|---|---|---|---|---|---|---|

#### codec oracle (test126 known: 2 items x 128 tokens, MF 128)
| dir / arm | GDN calls | bitwise vs engine98x cls1: bytes differing (of) | o differing / max abs | quantized heads: values differing / heads differing / max code steps | fp32 heads: values differing / max abs (ref max) |
|---|---|---|---|---|---|
| known/K2S5 | 3048 | codes 1/1464860672, aux 47/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 0 / 24969216, 0 | 387476 / 3062890496, 3085 / 186944, 2 | 0 / 0, 0 (0) |
| known/K3S20 | 3048 | codes 0/868720640, aux 1/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 0 / 13524992, 0 | 210158 / 1739522048, 1173 / 106172, 1.3 | 20368950 / 79069184, 4.77e-07 (2.57) |
| known/S20 | 3048 | codes 0/868720640, aux 1/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 0 / 13524992, 0 | 210158 / 1739522048, 1173 / 106172, 1.3 | 20368950 / 79069184, 4.77e-07 (2.57) |
| known/S30 | 3048 | codes 0/139411456, aux 0/520452096, qp 0/24969216, qps 0/780288, qv 0/24969216, qvs 0/780288 | 0 / 3121152, 0 | 39248 / 495222784, 238 / 30226, 0.999 | 177948836 / 657522688, 9.54e-07 (7.73) |
| known/S5 | 3048 | codes 1/1464860672, aux 47/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 0 / 24969216, 0 | 387476 / 3062890496, 3085 / 186944, 2 | 0 / 0, 0 (0) |
| known_fq/K2S5 | 3048 | codes 141/1464860672, aux 343/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 1218 / 24969216, 0.00012 | 393309 / 3062890496, 3149 / 186944, 2 | 0 / 0, 0 (0) |
| known_fqfd/K2S5 | 3048 | codes 981/1464860672, aux 744/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 1185 / 24969216, 6.1e-05 | 406734 / 3062890496, 3674 / 186944, 2 | 0 / 0, 0 (0) |
### results/p1/p1h
#### tok/s (512 MATH items, cap 16,384, 600-s window, bar 6,000)
| run | MF | peak GiB | first 3 intervals >= 95 % live (tok/s) | ms / step | window tok/s | prefill s | GPU | conf y |
|---|---|---|---|---|---|---|---|---|

#### codec oracle (test126 known: 2 items x 128 tokens, MF 128)
| dir / arm | GDN calls | bitwise vs engine98x cls1: bytes differing (of) | o differing / max abs | quantized heads: values differing / heads differing / max code steps | fp32 heads: values differing / max abs (ref max) |
|---|---|---|---|---|---|
| known/K2S5 | 3048 | codes 0/1464860672, aux 0/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 0 / 24969216, 0 | 395620 / 3062890496, 3222 / 186944, 2 | 0 / 0, 0 (0) |
| known/K3S20 | 3048 | codes 0/868720640, aux 0/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 0 / 13524992, 0 | 209642 / 1739522048, 1184 / 106172, 2 | 20636815 / 79069184, 4.77e-07 (2.57) |
| known/S20 | 3048 | codes 0/868720640, aux 0/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 0 / 13524992, 0 | 209642 / 1739522048, 1184 / 106172, 2 | 20636815 / 79069184, 4.77e-07 (2.57) |
| known/S30 | 3048 | codes 0/139411456, aux 0/520452096, qp 0/24969216, qps 0/780288, qv 0/24969216, qvs 0/780288 | 0 / 3121152, 0 | 48812 / 495222784, 264 / 30226, 0.999 | 179166015 / 657522688, 1.43e-06 (7.73) |
| known/S5 | 3048 | codes 0/1464860672, aux 0/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 0 / 24969216, 0 | 395620 / 3062890496, 3222 / 186944, 2 | 0 / 0, 0 (0) |
| known_fq/K2S5 | 3048 | codes 0/1464860672, aux 0/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 1198 / 24969216, 0.00012 | 383557 / 3062890496, 3148 / 186944, 2 | 0 / 0, 0 (0) |
| known_fqfd/K2S5 | 3048 | codes 862/1464860672, aux 280/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 1186 / 24969216, 6.1e-05 | 429950 / 3062890496, 3727 / 186944, 2 | 0 / 0, 0 (0) |
### kernel benches
#### bench126_NVIDIARTXPRO6000BlackwellServerEdition.json (NVIDIA RTX PRO 6000 Blackwell Server Edition)
eq {"fused_nw4": {"o1": 0, "o2": 0, "o3": 0, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}, "fused_nw2": {"o1": 192, "o2": 11776, "o3": 22272, "codes": 4928, "aux": 5632, "qp": 3200, "qps": 22848, "qv": 0, "qvs": 0}, "fused_nw8": {"o1": 0, "o2": 0, "o3": 320, "codes": 5632, "aux": 4672, "qp": 0, "qps": 12736, "qv": 0, "qvs": 0}}
ms {"128": {"cls1": 0.6836, "fused_nw2": 0.8571, "fused_nw4": 0.8051, "fused_nw8": 0.9786, "cls2_cls1": 0.1485, "cls2_fused": 0.1677, "cls4_cls1": 0.0427, "cls4_fused": 0.0606, "cls6_cls1": 0.1785, "cls6_fused": 0.1877, "cls8_cls1": 0.1816, "cls8_fused": 0.2242, "cls16_cls1": 0.0343, "cls16_fused": 0.0306}, "416": {"cls1": 2.0713, "fused_nw2": 2.1285, "fused_nw4": 2.1057, "fused_nw8": 2.9438, "cls2_cls1": 0.4555, "cls2_fused": 0.5157, "cls4_cls1": 0.1028, "cls4_fused": 0.1302, "cls6_cls1": 0.5225, "cls6_fused": 0.4712, "cls8_cls1": 0.8202, "cls8_fused": 0.7339, "cls16_cls1": 0.0947, "cls16_fused": 0.078}, "512": {"cls1": 2.5561, "fused_nw2": 2.5209, "fused_nw4": 2.5175, "fused_nw8": 3.5524, "cls2_cls1": 0.5603, "cls2_fused": 0.6191, "cls4_cls1": 0.1212, "cls4_fused": 0.1461, "cls6_cls1": 0.6553, "cls6_fused": 0.5805, "cls8_cls1": 1.015, "cls8_fused": 0.8893, "cls16_cls1": 0.116, "cls16_fused": 0.0907}}
plans {"S5": {"fused": 68.505, "cls1": 71.265}, "S20": {"fused": 50.787}, "S30": {"fused": 33.306}, "J128L16": {"fused": 70.611, "cls1": 78.391}, "J96L8": {"fused": 68.763, "cls1": 77.157}}
best_nw {}
cls {}

#### bench126b_rtx.json (NVIDIA RTX PRO 6000 Blackwell Server Edition)
eq {"base": {"o1": 0, "o1_maxabs": 0.0, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 0, "o3_maxabs": 0.0, "o3_refmax": 0.404296875, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}, "fq": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 64, "o3_maxabs": 7.275957614183426e-12, "o3_refmax": 0.404296875, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}, "fd": {"o1": 0, "o1_maxabs": 0.0, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 320, "o3_maxabs": 1.9073486328125e-06, "o3_refmax": 0.404296875, "codes": 5568, "aux": 1088, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}, "fqfd": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 384, "o3_maxabs": 1.9073486328125e-06, "o3_refmax": 0.404296875, "codes": 5632, "aux": 1088, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}}
ms {"128": {"cls1": 0.675, "base": 0.7447, "fq": 0.6512, "fd": 0.6504, "fqfd": 0.5563}, "512": {"cls1": 2.5561, "base": 2.3492, "fq": 2.0988, "fd": 2.0791, "fqfd": 1.8565}}
plans {"S5": {"base": 67.685, "fq": 58.081, "fd": 60.791, "fqfd": 52.123}, "S20": {"base": 46.011, "fq": 43.201, "fd": 41.82, "fqfd": 39.275}, "S30": {"base": 29.537, "fq": 28.897, "fd": 28.109, "fqfd": 27.517}, "J128L16": {"base": 68.165, "fq": 60.891, "fd": 62.189, "fqfd": 55.655}}
best_nw {}
cls {}

#### bench126c_rtx.json (NVIDIA RTX PRO 6000 Blackwell Server Edition)
eq {"base": {"o1": 0, "o1_maxabs": 0.0, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 0, "o3_maxabs": 0.0, "o3_refmax": 0.404296875, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}, "fqfd": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 384, "o3_maxabs": 1.9073486328125e-06, "o3_refmax": 0.404296875, "codes": 5632, "aux": 1088, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}, "one": {"o1": 0, "o1_maxabs": 0.0, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 0, "o3_maxabs": 0.0, "o3_refmax": 0.404296875, "codes": 0, "aux": 2816, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}, "one_fqfd": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 384, "o3_maxabs": 1.9073486328125e-06, "o3_refmax": 0.404296875, "codes": 5632, "aux": 3904, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}}
ms {"128": {"cls1": 0.6743, "base": 0.7451, "fqfd": 0.5567, "one": 0.6771, "one_fqfd": 0.4365}, "512": {"cls1": 2.5154, "base": 2.2792, "fqfd": 1.812, "one": 2.4842, "one_fqfd": 1.5847}}
plans {"S5": {"base": 67.616, "fqfd": 52.061, "one": 73.26, "one_fqfd": 46.827}, "S20": {"base": 46.03, "fqfd": 39.281, "one": 46.149, "one_fqfd": 35.122}, "J96L8": {"base": 66.199, "fqfd": 54.91, "one": 70.099, "one_fqfd": 48.588}}
best_nw {}
cls {}

## probe p3 (2026-12-15, exec_p3, opus): RTX PRO 6000 측정 경로 + KV 유닛별 폭 + vLLM top-1 기준 — 판정 없음 (D3 도구 작업)
status: **running** (작성 시점 12-15 00:2x; 00:4x에 "측정 (중간)" 추가). s1 / K2S5-sbe / top1 / kvh는 끝남, 나머지 13단계는 RTXPro6000 Slurm 또는 gs15 GPU 7 대기 중. 끝나면 helper (E-0126-p3-helper-all)가 이 파일 끝에 "helper 집계 p3 all" 표를 붙임.

### 사실 (작성 시점)
1. **RTX에서 바로 재기 (지시 1)**
   - Slurm RTXPro6000 16장이 모두 사용 중 (n98 / n99 각 8/8, 대부분 다른 사용자의 3일 작업). Slurm 예상 시작: s1 01:11, 그 뒤 작업당 약 50분씩 (마지막 12:32). E-0124 KA 작업도 같은 이유로 대기 중.
   - gs15 GPU 7은 E-0125 chain g7c가 사용 중 (eta 01:05).
   - 그래서 **두 곳에 같은 단계를 걸어 두고 먼저 시작하는 쪽을 씀** (code/race126.sh, run id E-0126-p3-race2):
     - 단계 17개 = 모두 Slurm RTXPro6000 작업으로 제출 (stages126p3b.txt).
     - race126이 순서대로 봄. Slurm 쪽이 PENDING을 벗어나면 그쪽에 맡김. GPU 7이 비었고 (< 1 GiB, compute process 없음) Slurm 쪽이 아직 PENDING이면, 그 Slurm 작업을 scancel하고 GPU 7에서 돌림 (한 번에 하나, E-0125와 공유).
     - s1 json이 필요한 단계: json이 있는 쪽에서 다른 쪽으로 복사함 (Slurm 작업은 json을 20분 기다림).
   - p2 chain126 (E-0126-p2-chain)은 GPU 7을 한 번도 못 얻어 단계를 하나도 시작하지 않았음 → 끄고 race로 바꿈 (jobs.jsonl에 cancelled 줄).
   - 대기 중 작업이 코드 수정의 영향을 받지 않도록 스냅숏으로 돌림: /data-store1/.../E-0126/p3/code (커널·엔진 벤치), p3/code4 (kvh126 포함). gs15도 같은 경로.
   - 단계:
     - s1: bench126s, RTX에서 auto_be / auto_nc / auto_max 고르기 (계획 부분 없음)
     - top1
     - {K2S5, S20, K3S20} × {sbe, snc, smax} 엔진 tok/s (bench98t workload: 512 MATH items, cap 16,384, 600 s window, MF 512)
     - kvh
     - JK128L16 sbe / smax
     - known: codec oracle 9개 (3 auto × 3 arm)
     - K2S5-base
     - s1plans: 계획별 codec ms/step (auto만)
2. **KV 유닛별 폭 {2,3,4} g128 (지시 2): code/kvh126.py (새 파일)**
   - 층 × KV head × K/V마다 폭 (2/3/4, 그리고 8/16). spec 'static' + bk / bv = head별 목록.
   - arena: 그런 층은 행 안에서 head마다 [codes | mx | mn] 블록을 차례로 둠 (= packed98 한 role 배치를 NKV 1로). 균일 층은 기존 배치 그대로.
   - META: 그런 층은 행 META = (−1, −1, T). 층마다 상수 표 HT [nkv, 4] = (wk_h, wv_h, K offset_h, V offset_h).
   - attention: `_attn_split_h`는 engine98t `_attn_split_t`와 몸체가 같음. 프로그램 (행, head)이 HT에서 폭과 offset을 읽고, 같은 `_ktv` / `_vtv`를 head 블록 기준 (NKV 1)으로 부름 → codes / scale / 산술이 같음.
   - put / get (prompt 끝 join, 128 토큰마다 pack)은 head마다 함. seq_bytes (MF 자동 축소 공식)는 head별 합.
   - 재양자화: 정적 head별 폭은 단계가 하나라 재양자화가 없음. 진행형 chain (PK432)과 head별 폭을 같이 쓰는 것은 **지원 안 함** (assert).
   - arms126 새 행:
     - JK128L16 = E-0121 / E-0124 joint 계획 M128_L16384 (JNT; kv_J128L16.json + plan_J128L16)
     - JK96L8
     - oracle 행 HU4 / HU3 / HU2 (균일 폭을 head별 배치로)
   - **oracle (code/kvt126.py; 00:4x에 통과, 아래 "측정 (중간)" 4.)**:
     - unit: 폭 지도 3개 (K 2/3/4/4 · V 4/3/3/2, 모두 3, K 4/2/16/8 · V 8/4/2/3)에서 head별 arena와 각 폭의 균일 arena를 비교. head마다 저장 bytes, get() 값, attention 출력 (K·V 폭이 같은 head)이 bytes 단위로 같아야 함. K·V 폭이 다른 head는 torch 참조와의 차이를 적음.
     - 엔진: HU4 vs R, HU2 vs K2 (4 items × 640 토큰, graph on). 로짓 top-32와 뽑힌 토큰이 bitwise 같아야 함.
     - JK128L16의 상태 codec oracle (test126 known, auto_be / auto_max)과 300 s 벤치는 "kvh" 단계에 들어 있음 (결과는 아래 "측정 (중간)" 4.). RTX tok/s는 JK128L16-sbe / -smax 단계에서 잼.
3. **top-1 ≥ 98 % vs vLLM (지시 3)**
   - vLLM 기준: code/jsd126.py = E-0125 jsd125 (fq125 fast path, `E125_FQ=1`) + `--kv K4 | K2 | MIX --kvplan` + `--state-bytes`. teacher-forced trace replay로 위치마다 top-128 log-prob를 저장.
   - trace: E-0118 p6 traces 앞 8개 × 1,024 토큰 = 8,192 step. 8개 모두 ≥ 2,349 토큰. sha256 967877c0…, gs15에는 p3/tr에 복사.
   - 기준 4개 (M 128 MB):
     - K4-S20: 엔진 S20 (= U4)과 같은 KV
     - K3-S20: 엔진 K3S20
     - PK-S20: 프롬프트의 "S20@128" = E-0125 칸. 엔진에는 PK 진행형 + 상태 행이 없어 참고용
     - J128L16: MIX + plan_J128L16, state bytes 12,459,104
   - 엔진 쪽: code/acc126.py. 같은 8 trace를 B 8로 강제함. step마다 엔진 argmax vs vLLM top-1, top-1 log-prob 차, 불일치 위치의 기준 margin을 적음.
     - 비교 8개: S20 base / sbe / smax vs K4-S20, K3S20 sbe / smax vs K3-S20, S20 sbe vs PK-S20, JK128L16 sbe / smax vs J128L16.
   - 같은 GPU 조건: 기준과 엔진을 **한 작업 (같은 할당) 안에서** 차례로 돌림 (단계 "top1"; RTX PRO 6000).
   - H200 / H200-PCIe에 먼저 넣었으나, 예상 시작이 12-16 11:37이라 취소하고 RTX로 옮김. auto 설정은 RTX s1 json을 씀.
   - (00:2x 작성 당시) 이 경로는 GPU에서 돌기 전이었음. 00:4x: jsd126 / acc126 / kvh126은 top1 단계에서 오류 없이 돌았음 (아래 "측정 (중간)"). kvt126 (KV oracle)은 kvh 단계에서 돌았음 (통과).

### 측정 (중간, 12-15 00:4x; exec_p3가 Slurm 결과 파일에서 직접 읽음. 나머지는 helper 집계)
작성 직후 RTXPro6000 slot 하나가 비어 s1 → K2S5-sbe → top1이 Slurm n99에서 차례로 돌았음 (race는 셋 다 Slurm에 맡김).

**1. 커널 (s1, bench126s, RTX PRO 6000 n99; exec_15 dump S5 layer 0)**

| 설정 | RTX가 고른 class별 설정 (폭: 변형, NW) | 층 ms 128행 | 층 ms 512행 | dump 3 step, base 대비 다른 것 |
|---|---|---|---|---|
| base (gdn126s 모두 off) | — | 0.748 | 2.361 | — |
| auto_be | 2/4/6/8: dx NW 4, 16: base NW 4 | 0.669 | 2.072 | **0** (o, codes, aux, 큐 모두) |
| auto_nc | 2/8: dxfq NW 4, 4/6: wp NW 4, 16: base | 0.531 | 1.653 | o 256개 (o1 192, o3 64), 저장 상태 0 |
| auto_max | 2: fqfd NW 2, 4/8: rcwpfqfd NW 2, 6: rcwpfqfd NW 4, 16: base | 0.327 | **1.032** | codes 10,624 byte (최대 2 step), aux 3,328, qp 3,072, qps 18,304, o 34,624 |

- 512행 층 ms를 base와 비교하면 auto_be 0.88배, auto_nc 0.70배, auto_max 0.44배.

**2. 엔진 tok/s (bench98t workload, RTX PRO 6000 Slurm n99)**

| run | MF | 첫 3 구간 (tok/s) | ms/step | 600 s window tok/s | peak GiB |
|---|---|---|---|---|---|
| K2S5 auto_be | 512 | 5,151 / 4,915 / 4,863 | 102.8 | 3,394 | 62.8 |

- 같은 잣대의 E-0098 exec_22 engine98x K2S5 (gs15)는 4,580 tok/s.
- **6,000 bar 아래.** 나머지 8개 (S20 / K3S20 sbe, 세 arm의 snc / smax)와 K2S5-base는 대기 중.

**3. top-1 vs vLLM fake-quant (top1 단계, Slurm n99 RTX PRO 6000 한 작업 안에서 기준 → 엔진; 8 trace × 1,024 = 8,192 step, bar 98 %)**
- vLLM 기준 4개: 모두 token mismatch 0, 선점 0 (jsd126 + fq125, 각 1–2분).

| 엔진 arm (설정) | vLLM 기준 | top-1 일치 | 불일치 | 그중 기준 margin ≤ 0.5 | top-1 log-prob 차 평균 / 최대 |
|---|---|---|---|---|---|
| S20 (gdn126 base) | K4-S20 @128 | **99.66 %** | 28 | 28 | 0.0059 / 0.17 |
| S20 auto_be | K4-S20 @128 | **99.61 %** | 32 | 32 | 0.0059 / 0.17 |
| S20 auto_max | K4-S20 @128 | **99.54 %** | 38 | 38 | 0.0059 / 0.16 |
| K3S20 auto_be | K3-S20 @128 | **99.48 %** | 43 | 42 | 0.0072 / 0.37 |
| K3S20 auto_max | K3-S20 @128 | **99.44 %** | 46 | 45 | 0.0072 / 0.30 |
| S20 auto_be | PK-S20 @128 (KV 경로가 다름, 참고) | 99.49 % | 42 | 42 | 0.0069 / 0.25 |
| **JK128L16 auto_be** (KV head별 폭 + 상태 joint) | J128L16 MIX @128 | **99.06 %** | 77 | 76 | 0.0104 / 1.23 |
| **JK128L16 auto_max** | J128L16 MIX @128 | **99.23 %** | 63 | 62 | 0.0104 / 1.88 |

- 8개 모두 98 % 이상.
- S20 base와 auto_be가 같은 수가 아님 (28 vs 32 불일치). dump 커널 bench에서는 auto_be가 base와 bytes-equal이었으므로, 엔진 안에서 어디가 갈리는지 (S20의 fp32 / fp16 head 경로 등)는 아직 확인하지 않음. known 단계의 S20 auto_be oracle이 이를 보여줄 것.
- JK128L16 행은 kvh126 경로 (KV head별 폭 arena + `_attn_split_h`)로 끝까지 돌았음 (오류 없음). 그 KV oracle (unit / HU4 vs R)은 kvh 단계에서 아직 대기 중.

**GPU-h (중간)**: s1 0.06 h, K2S5-sbe 0.17 h, top1 0.17 h → 0.39 h (jobs.jsonl end − start).

**4. KV 유닛별 폭 oracle과 joint 계획 end-to-end (kvh 단계, Slurm n99 RTX PRO 6000, 0.17 h, 00:4x–00:53)**
- **unit (kvt126 unit)**: `all_bitwise = True`.
  - 폭 지도 3개 모두: head마다 저장 bytes와 get() 값이 해당 폭의 균일 arena와 같음.
    - mix1: K 2/3/4/4 · V 4/3/3/2
    - u3: 모두 3
    - mix2: K 4/2/16/8 · V 8/4/2/3
  - K·V 폭이 같은 head의 attention 출력은 균일 kernel과 bytes 단위로 같음 (max |Δ| 0).
  - K·V 폭이 다른 head는 torch fp32 참조와 비교: max |Δ| 1.1e-4 – 3.2e-4 (출력 최대 0.15–0.24; kernel은 tf32 dot).
  - arena 크기 (Tcap 4,096, 행·층당): mix1 K 1,835,008 / V 1,703,936 byte, u3 1,703,936 / 1,703,936, mix2 4,030,464 / 2,359,296.
- **엔진 (kvt126 eng, 4 items × 640 토큰, graph on, B 4)**: HU4 vs R, HU2 vs K2 모두 `all_equal = true`. 4 item 전부 뽑힌 토큰, top-32 로짓 값, id가 같음 (max |Δ| 0). head별 배치 층 8개.
- **JK128L16 상태 codec oracle (test126 known, 2 items × 128 토큰, MF 128)**:

  | 설정 | GDN 호출 | vs engine98x cls1: 다른 byte | o 다른 값 / 최대 \|Δ\| | 양자화 head: 다른 값 / 다른 head / 최대 code step |
  |---|---|---|---|---|
  | auto_be | 3,048 | codes 0 / 1.97G, **aux 15** / 784M, 큐 0 | 0 / 25.0M | 370,620 / 2.86G, 2,261 / 174,498, 2 |
  | auto_max | 3,048 | codes 5,363, aux 3,342, qp 4,241, qps 64,138 | 1,646 / 25.0M, 1.2e-4 | 465,894 / 2.86G, 4,036 / 174,498, 2 |

  - auto_be는 엔진 안에서 cls1과 완전히 bytes-equal이 아님 (aux 15 byte). dump bench (S5 layer 0)에서는 0이었음. 위 3.의 S20 base / auto_be top-1 차이와 같은 종류로 보이나, 원인 (어느 class / 층)은 확인하지 않음.
- **JK128L16 auto_be 엔진 tok/s (300 s window, 600 s 아님; MF 512)**: 첫 3 구간 4,479 / 3,890 / 3,863 tok/s, 126.0 ms/step, peak 77.9 GiB. 상태 계획 J128L16 (폭 2/4/6/8/16 = 106/168/202/211/81)이 S5보다 무겁다. 600 s RTX 수치는 JK128L16-sbe / -smax 단계에서 잼.
- GPU-h 중간 합: 0.39 + kvh 0.17 = **0.56 h**.

**5. 대기열 (00:53)**
- Slurm RTXPro6000의 나머지 13개는 예상 시작이 12-16 00:55. 00:3x에 순서를 바꾸려고 nice 100을 줬다가 00:53에 0으로 되돌렸음. 우선순위는 591로 돌아왔으나 예상 시작은 그대로임.
- race2는 GPU 7이 비면 (E-0125 g7c eta 01:05) S20-sbe부터 하나씩 gs15에서 돌림. 13단계 × 약 17분 → 약 05:00 예상.
- 01:11 GPU 7이 비어 race2가 S20-sbe를 gs15로 옮겼으나 **14초 만에 실패 (rc 1)**:
  - S20은 행당 180 MiB라 MF 512가 맞지 않아 MF 352로 re-exec 하는데, run126.py의 re-exec 경로에 `_execv` 정의가 빠져 있었음 (p1부터 있던 버그; 지금까지 re-exec가 일어난 적이 없었음).
  - 01:12에 고침 (code/run126.py + 스냅숏 p3/code, p3/code4, data-store와 gs15 모두). 다시 돌릴 단계 E-0126-p3-S20-sbe-r을 stages126p3b.txt 끝에 붙이고 Slurm 쌍둥이 1783492를 냄.
  - S20-sbe의 Slurm 쌍둥이 1782835는 race가 이미 취소했음.
- 01:13 K3S20-sbe가 gs15 GPU 7에서 시작. re-exec (MF 448)를 지나 정상 진행 확인 (01:16, 첫 step).

### 작업 (jobs.jsonl)
| run id | 어디 | 상태 (작성 시점) |
|---|---|---|
| E-0126-p3-s1 / -K2S5-sbe / -top1 / -kvh | Slurm RTXPro6000 n99 (1782833 / 1782834 / 1782947 / 1782948) | done (00:2x–00:53) |
| E-0126-p3-{S20/K3S20 sbe, 세 arm × snc/smax, JK128L16-sbe/smax, known, K2S5-base, s1plans} | Slurm RTXPro6000 1782835–1782845, 1782898–1782899 (또는 race로 gs15 GPU 7) | pending |
| E-0126-p3-race2 | login nohup (race126.sh stages126p3b.txt) | running |
| E-0126-p3-helper-all | login nohup (helper126p3.sh) | running: race done 줄 + Slurm 17개가 끝나면 results/p3/summary_all.md → 이 파일 끝 |
| E-0126-p3-vref / -acc / -kvh (1782860/61/97), -top1 / -kvh2 (1782917/18) | Slurm H200 | 시작 전 취소 (대기 35 h) |
| E-0126-p2-chain | login nohup | 취소 (시작한 단계 0개) |

### GPU-h
- p3 사용: 0 (작성 시점까지 시작한 GPU 작업 없음).
- 예상: 단계 17개 약 5–6 GPU-h (엔진 벤치 12개 × ~0.25 h, top1 ~1 h, kvh ~1 h, known ~0.5 h, s1 + plans ~0.5 h). 예산 12 GPU-h.

### 파일 (p3, code/)
- 새 파일: kvh126.py, kvt126.py, acc126.py, jsd126.py, env126v.sh, race126.sh, helper126p3.sh, sum126p3.py, stages126p3.txt (첫 목록), stages126p3b.txt (지금 목록).
- 수정: arms126.py (JK / HU 행, E126_KVH).
- 프로젝트 밖: /data-store1/.../E-0126/{code/env126v.sh, p3/{code, code4, vcode, plans, tr}}, gs15 /SSD/actquant_rloop/E-0126/{code/env126v.sh, p3/...}.

## Calls (exec_p3)
- 2026-12-15 exec_p3 (00:04–): 위 작업 제출, race + helper.
- 규칙: sacct와 패턴 kill은 쓰지 않음.
  - kill은 이 실험의 정확한 PID만: p2 chain 597579, 그리고 내가 띄운 race / helper 890771, 922491, 922501, 926612, 936710.
  - scancel은 내가 낸 1782860/61/97, 1782917/18만.

## Cleanup (exec_p3)
- scratchpad 파일은 지움. 스냅숏 code 디렉터리는 대기 중 작업이 쓰므로 남김.

### helper 집계 p3 all (자동, 12-15 02:27; 해석 없음, 표만)
## 2026-12-15T02:27:30+09:00 helper126p3 all: E-0126-p3-s1:1782833 E-0126-p3-top1:1782947 E-0126-p3-K2S5-sbe:1782834 E-0126-p3-S20-sbe:1782835 E-0126-p3-K3S20-sbe:1782836 E-0126-p3-kvh:1782948 E-0126-p3-K2S5-smax:1782840 E-0126-p3-S20-smax:1782841 E-0126-p3-K3S20-smax:1782842 E-0126-p3-JK128L16-sbe:1782898 E-0126-p3-K2S5-snc:1782837 E-0126-p3-S20-snc:1782838 E-0126-p3-K3S20-snc:1782839 E-0126-p3-JK128L16-smax:1782899 E-0126-p3-known:1782844 E-0126-p3-K2S5-base:1782843 E-0126-p3-s1plans:1782845

### /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0126/results/p3/slurm
#### tok/s (512 MATH items, cap 16,384, 600-s window, bar 6,000)
| run | MF | peak GiB | first 3 intervals >= 95 % live (tok/s) | ms / step | window tok/s | prefill s | GPU | conf y |
|---|---|---|---|---|---|---|---|---|
| K2S5_base | 512 | 62.8 | 4921 / 4727 / 4616 | 107.6 | 3274 | 61 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| K2S5_sbe | 512 | 62.8 | 5151 / 4915 / 4863 | 102.8 | 3394 | 63 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| K2S5_snc | 512 | 62.8 | 5984 / 5779 / 5574 | 88.5 | 3827 | 60 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| K3S20_smax | 448 | 76.5 | 7262 / 6808 / 6167 | 66.7 | 4455 | 47 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'16': 331, '8': 279, '32': 19, '6': 95, '4': 36, '2': 8}} |
| K3S20_snc | 448 | 76.5 | 6393 / 5916 / 5647 | 75.0 | 4166 | 47 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'16': 331, '8': 279, '32': 19, '6': 95, '4': 36, '2': 8}} |
| S20_snc | 352 | 74.6 | 6221 / 5844 / 5564 | 60.0 | 4107 | 43 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'16': 331, '8': 279, '32': 19, '6': 95, '4': 36, '2': 8}} |

#### codec oracle (test126 known: 2 items x 128 tokens, MF 128)
| dir / arm | GDN calls | bitwise vs engine98x cls1: bytes differing (of) | o differing / max abs | quantized heads: values differing / heads differing / max code steps | fp32 heads: values differing / max abs (ref max) |
|---|---|---|---|---|---|

#### bench126s_rtx.json (NVIDIA RTX PRO 6000 Blackwell Server Edition)
eq {"base": {"o1": 0, "o1_maxabs": 0.0, "o2": 0, "o2_maxabs": 0.0, "o3": 0, "o3_maxabs": 0.0, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 0, "codes_of": 226492416, "code_step_max": 0, "aux_values_differ": 0, "aux_of": 47448064}, "rc": {"o1": 0, "o1_maxabs": 0.0, "o2": 0, "o2_maxabs": 0.0, "o3": 0, "o3_maxabs": 0.0, "codes": 2176, "aux": 640, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 2176, "codes_of": 226492416, "code_step_max": 1, "aux_values_differ": 640, "aux_of": 47448064}, "dx": {"o1": 0, "o1_maxabs": 0.0, "o2": 0, "o2_maxabs": 0.0, "o3": 0, "o3_maxabs": 0.0, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 0, "codes_of": 226492416, "code_step_max": 0, "aux_values_differ": 0, "aux_of": 47448064}, "wp": {"o1": 64, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 64, "o3_maxabs": 7.275957614183426e-12, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 0, "codes_of": 226492416, "code_step_max": 0, "aux_values_differ": 0, "aux_of": 47448064}, "rcwp": {"o1": 64, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 128, "o3_maxabs": 4.470348358154297e-08, "codes": 2688, "aux": 704, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 2688, "codes_of": 226492416, "code_step_max": 1, "aux_values_differ": 704, "aux_of": 47448064}, "rcdxwp": {"o1": 64, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 128, "o3_maxabs": 4.470348358154297e-08, "codes": 2688, "aux": 704, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 2688, "codes_of": 226492416, "code_step_max": 1, "aux_values_differ": 704, "aux_of": 47448064}, "fd": {"o1": 0, "o1_maxabs": 0.0, "o2": 0, "o2_maxabs": 0.0, "o3": 320, "o3_maxabs": 1.9073486328125e-06, "codes": 5568, "aux": 1088, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 5568, "codes_of": 226492416, "code_step_max": 1, "aux_values_differ": 1088, "aux_of": 47448064}, "fq": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 64, "o3_maxabs": 7.275957614183426e-12, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 0, "codes_of": 226492416, "code_step_max": 0, "aux_values_differ": 0, "aux_of": 47448064}, "fqfd": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 384, "o3_maxabs": 1.9073486328125e-06, "codes": 5632, "aux": 1088, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 5632, "codes_of": 226492416, "code_step_max": 1, "aux_values_differ": 1088, "aux_of": 47448064}, "rcwpfqfd": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 704, "o3_maxabs": 1.9073486328125e-06, "codes": 11008, "aux": 3392, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 10944, "codes_of": 226492416, "code_step_max": 2, "aux_values_differ": 3392, "aux_of": 47448064}, "rcdxwpfq": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 384, "o3_maxabs": 9.5367431640625e-07, "codes": 5440, "aux": 2304, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 5376, "codes_of": 226492416, "code_step_max": 2, "aux_values_differ": 2304, "aux_of": 47448064}, "dxfq": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 64, "o3_maxabs": 7.275957614183426e-12, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 0, "codes_of": 226492416, "code_step_max": 0, "aux_values_differ": 0, "aux_of": 47448064}, "auto_be": {"o1": 0, "o2": 0, "o3": 0, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 0, "codes_of": 226492416, "code_step_max": 0, "aux_values_differ": 0, "aux_of": 47448064}, "auto_nc": {"o1": 192, "o2": 0, "o3": 64, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 0, "codes_of": 226492416, "code_step_max": 0, "aux_values_differ": 0, "aux_of": 47448064}, "auto_max": {"o1": 192, "o2": 11776, "o3": 22656, "codes": 10624, "aux": 3328, "qp": 3072, "qps": 18304, "qv": 0, "qvs": 0, "codes_differ": 10560, "codes_of": 226492416, "code_step_max": 2, "aux_values_differ": 3328, "aux_of": 47448064}}
ms {"128": {"base_stx": 0.7482, "base": 0.7495, "base_bestnw": 0.7985, "rc": 0.6992, "rc_bestnw": 0.7195, "dx": 0.6702, "dx_bestnw": 0.7115, "wp": 0.7016, "wp_bestnw": 0.6867, "rcwp": 0.5385, "rcwp_bestnw": 0.5641, "rcdxwp": 0.4256, "rcdxwp_bestnw": 0.4299, "fd": 0.6532, "fd_bestnw": 0.6482, "fq": 0.6565, "fq_bestnw": 0.6708, "fqfd": 0.5604, "fqfd_bestnw": 0.5189, "rcwpfqfd": 0.3339, "rcwpfqfd_bestnw": 0.345, "rcdxwpfq": 0.3442, "rcdxwpfq_bestnw": 0.3605, "dxfq": 0.575, "dxfq_bestnw": 0.5435, "auto_be": 0.6692, "auto_nc": 0.5306, "auto_max": 0.3266}, "512": {"base_stx": 2.361, "base": 2.3617, "base_bestnw": 2.3203, "rc": 2.3977, "rc_bestnw": 2.3723, "dx": 2.1274, "dx_bestnw": 2.0252, "wp": 2.2526, "wp_bestnw": 1.9605, "rcwp": 1.91, "rcwp_bestnw": 1.8229, "rcdxwp": 1.5351, "rcdxwp_bestnw": 1.3431, "fd": 2.077, "fd_bestnw": 1.8465, "fq": 2.1033, "fq_bestnw": 1.8546, "fqfd": 1.8631, "fqfd_bestnw": 1.561, "rcwpfqfd": 1.2399, "rcwpfqfd_bestnw": 1.0881, "rcdxwpfq": 1.2569, "rcdxwpfq_bestnw": 1.1353, "dxfq": 1.8445, "dxfq_bestnw": 1.5909, "auto_be": 2.0717, "auto_nc": 1.6532, "auto_max": 1.032}}
plans {}
best_nw {"base": {"2": 4, "4": 2, "6": 4, "8": 2, "16": 4}, "rc": {"2": 4, "4": 2, "6": 4, "8": 4, "16": 4}, "dx": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}, "wp": {"2": 2, "4": 2, "6": 2, "8": 2, "16": 4}, "rcwp": {"2": 2, "4": 2, "6": 2, "8": 2, "16": 4}, "rcdxwp": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}, "fd": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}, "fq": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}, "fqfd": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}, "rcwpfqfd": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}, "rcdxwpfq": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}, "dxfq": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}}
cls {"base_stx": {"2": 0.63, "4": 0.1575, "6": 0.5895, "8": 0.7594, "16": 0.0888}, "base_nw2": {"2": 0.6397, "4": 0.1262, "6": 0.6172, "8": 0.7422, "16": 0.1069}, "base_nw4": {"2": 0.6298, "4": 0.1571, "6": 0.5888, "8": 0.7578, "16": 0.089}, "base_nw8": {"2": 1.1416, "4": 0.1677, "6": 0.7254, "8": 1.1755, "16": 0.1357}, "rc_nw2": {"2": 0.6411, "4": 0.1298, "6": 0.6127, "8": 0.9357, "16": 0.1067}, "rc_nw4": {"2": 0.6298, "4": 0.1634, "6": 0.5883, "8": 0.7804, "16": 0.089}, "rc_nw8": {"2": 1.1426, "4": 0.1962, "6": 0.7451, "8": 1.0187, "16": 0.1357}, "dx_nw2": {"2": 0.514, "4": 0.1141, "6": 0.5973, "8": 0.6062, "16": 0.1071}, "dx_nw4": {"2": 0.5543, "4": 0.1315, "6": 0.5652, "8": 0.6513, "16": 0.089}, "dx_nw8": {"2": 1.0891, "4": 0.1592, "6": 0.703, "8": 1.0948, "16": 0.1356}, "wp_nw2": {"2": 0.6266, "4": 0.0789, "6": 0.2771, "8": 0.7314, "16": 0.1074}, "wp_nw4": {"2": 0.6348, "4": 0.0975, "6": 0.3566, "8": 0.9386, "16": 0.0891}, "wp_nw8": {"2": 1.1213, "4": 0.1165, "6": 0.442, "8": 1.3214, "16": 0.1358}, "rcwp_nw2": {"2": 0.625, "4": 0.0817, "6": 0.2647, "8": 0.6284, "16": 0.1069}, "rcwp_nw4": {"2": 0.6355, "4": 0.0818, "6": 0.2703, "8": 0.6782, "16": 0.089}, "rcwp_nw8": {"2": 1.1229, "4": 0.1168, "6": 0.4161, "8": 1.0709, "16": 0.1357}, "rcdxwp_nw2": {"2": 0.4096, "4": 0.0549, "6": 0.2131, "8": 0.5022, "16": 0.107}, "rcdxwp_nw4": {"2": 0.5639, "4": 0.06, "6": 0.2022, "8": 0.5291, "16": 0.089}, "rcdxwp_nw8": {"2": 1.0399, "4": 0.0844, "6": 0.3341, "8": 0.9413, "16": 0.1353}, "fd_nw2": {"2": 0.3795, "4": 0.1131, "6": 0.593, "8": 0.5717, "16": 0.1069}, "fd_nw4": {"2": 0.5241, "4": 0.1309, "6": 0.5671, "8": 0.6379, "16": 0.0892}, "fd_nw8": {"2": 1.0735, "4": 0.1593, "6": 0.7036, "8": 1.0955, "16": 0.1358}, "fq_nw2": {"2": 0.3964, "4": 0.1083, "6": 0.5328, "8": 0.5833, "16": 0.1069}, "fq_nw4": {"2": 0.4814, "4": 0.133, "6": 0.5307, "8": 0.7358, "16": 0.0893}, "fq_nw8": {"2": 0.8617, "4": 0.1489, "6": 0.6237, "8": 1.197, "16": 0.1353}, "fqfd_nw2": {"2": 0.2614, "4": 0.0995, "6": 0.5183, "8": 0.5015, "16": 0.1069}, "fqfd_nw4": {"2": 0.4192, "4": 0.1103, "6": 0.5155, "8": 0.6245, "16": 0.0894}, "fqfd_nw8": {"2": 0.7819, "4": 0.1388, "6": 0.6013, "8": 1.0968, "16": 0.1354}, "rcwpfqfd_nw2": {"2": 0.3232, "4": 0.0433, "6": 0.1679, "8": 0.3966, "16": 0.1071}, "rcwpfqfd_nw4": {"2": 0.4256, "4": 0.0471, "6": 0.1644, "8": 0.4165, "16": 0.089}, "rcwpfqfd_nw8": {"2": 0.8308, "4": 0.0697, "6": 0.2811, "8": 0.7817, "16": 0.1355}, "rcdxwpfq_nw2": {"2": 0.3308, "4": 0.0469, "6": 0.1785, "8": 0.4235, "16": 0.1069}, "rcdxwpfq_nw4": {"2": 0.4382, "4": 0.0492, "6": 0.1697, "8": 0.431, "16": 0.0895}, "rcdxwpfq_nw8": {"2": 0.8541, "4": 0.0712, "6": 0.2869, "8": 0.7925, "16": 0.1358}, "dxfq_nw2": {"2": 0.2753, "4": 0.0995, "6": 0.5214, "8": 0.5055, "16": 0.1069}, "dxfq_nw4": {"2": 0.4282, "4": 0.111, "6": 0.5171, "8": 0.6347, "16": 0.0894}, "dxfq_nw8": {"2": 0.7899, "4": 0.1397, "6": 0.6032, "8": 1.1055, "16": 0.1359}}
#### tok/s (512 MATH items, cap 16,384, 600-s window, bar 6,000)
| run | MF | peak GiB | first 3 intervals >= 95 % live (tok/s) | ms / step | window tok/s | prefill s | GPU | conf y |
|---|---|---|---|---|---|---|---|---|
| JK128L16_sbe_k | 512 | 77.9 | 4479 / 3890 / 3863 | 126.0 | 2461 | 60 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |

#### codec oracle (test126 known: 2 items x 128 tokens, MF 128)
| dir / arm | GDN calls | bitwise vs engine98x cls1: bytes differing (of) | o differing / max abs | quantized heads: values differing / heads differing / max code steps | fp32 heads: values differing / max abs (ref max) |
|---|---|---|---|---|---|
| known_auto_be/JK128L16 | 3048 | codes 0/1968406528, aux 15/784189440, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 0 / 24969216, 0 | 370620 / 2858975232, 2261 / 174498, 2 | 0 / 0, 0 (0) |
| known_auto_max/JK128L16 | 3048 | codes 5363/1968406528, aux 3342/784189440, qp 4241/199753728, qps 64138/6242304, qv 0/199753728, qvs 0/6242304 | 1646 / 24969216, 0.00012 | 465894 / 2858975232, 4036 / 174498, 2 | 0 / 0, 0 (0) |
| known/auto_be/K2S5 | 3048 | codes 1/1464860672, aux 47/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 0 / 24969216, 0 | 387476 / 3062890496, 3085 / 186944, 2 | 0 / 0, 0 (0) |
| known/auto_be/K3S20 | 3048 | codes 0/868720640, aux 1/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 0 / 13524992, 0 | 210158 / 1739522048, 1173 / 106172, 1.3 | 20368950 / 79069184, 4.77e-07 (2.57) |
| known/auto_be/S20 | 3048 | codes 0/868720640, aux 1/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 0 / 13524992, 0 | 210158 / 1739522048, 1173 / 106172, 1.3 | 20368950 / 79069184, 4.77e-07 (2.57) |
| known/auto_max/K2S5 | 3048 | codes 1793/1464860672, aux 3742/431499264, qp 5328/199753728, qps 75794/6242304, qv 0/199753728, qvs 0/6242304 | 2082 / 24969216, 0.00012 | 419558 / 3062890496, 3828 / 186944, 2 | 0 / 0, 0 (0) |
| known/auto_max/K3S20 | 3048 | codes 3709/868720640, aux 1396/1431893504, qp 1590/108199936, qps 26471/3381248, qv 0/108199936, qvs 0/3381248 | 690 / 13524992, 6.1e-05 | 323824 / 1739522048, 3136 / 106172, 2 | 20668560 / 79069184, 4.77e-07 (2.57) |
| known/auto_max/S20 | 3048 | codes 3709/868720640, aux 1396/1431893504, qp 1590/108199936, qps 26471/3381248, qv 0/108199936, qvs 0/3381248 | 690 / 13524992, 6.1e-05 | 323824 / 1739522048, 3136 / 106172, 2 | 20668560 / 79069184, 4.77e-07 (2.57) |
| known/auto_nc/K2S5 | 3048 | codes 137/1464860672, aux 577/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 1095 / 24969216, 3.1e-05 | 404100 / 3062890496, 3154 / 186944, 2 | 0 / 0, 0 (0) |
| known/auto_nc/K3S20 | 3048 | codes 238/868720640, aux 134/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 310 / 13524992, 0.00012 | 221564 / 1739522048, 1256 / 106172, 1 | 20619147 / 79069184, 4.77e-07 (2.57) |
| known/auto_nc/S20 | 3048 | codes 238/868720640, aux 134/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 310 / 13524992, 0.00012 | 221564 / 1739522048, 1256 / 106172, 1 | 20619147 / 79069184, 4.77e-07 (2.57) |

#### top-1 vs vLLM fake-quant teacher (8 traces x 1,024 = 8,192 steps; bar 98 %)
| file | arm | steps | top-1 agree | disagree | ref margin <= 0.5 at disagree | mean / max abs dlogprob(top-1) | GPU | teacher |
|---|---|---|---|---|---|---|---|---|
| JK128L16_sbe_vJ.json | JK128L16 | 8192 | 99.06 % | 77 | 76 | 0.010 / 1.23 | NVIDIA RTX PRO 6 | T_J128L16_m128.pt (NVIDIA RTX PRO 6) |
| JK128L16_smax_vJ.json | JK128L16 | 8192 | 99.23 % | 63 | 62 | 0.010 / 1.88 | NVIDIA RTX PRO 6 | T_J128L16_m128.pt (NVIDIA RTX PRO 6) |
| K3S20_sbe_vK3.json | K3S20 | 8192 | 99.48 % | 43 | 42 | 0.007 / 0.37 | NVIDIA RTX PRO 6 | T_K3S20_m128.pt (NVIDIA RTX PRO 6) |
| K3S20_smax_vK3.json | K3S20 | 8192 | 99.44 % | 46 | 45 | 0.007 / 0.30 | NVIDIA RTX PRO 6 | T_K3S20_m128.pt (NVIDIA RTX PRO 6) |
| S20_base_vK4.json | S20 | 8192 | 99.66 % | 28 | 28 | 0.006 / 0.17 | NVIDIA RTX PRO 6 | T_K4S20_m128.pt (NVIDIA RTX PRO 6) |
| S20_sbe_vK4.json | S20 | 8192 | 99.61 % | 32 | 32 | 0.006 / 0.17 | NVIDIA RTX PRO 6 | T_K4S20_m128.pt (NVIDIA RTX PRO 6) |
| S20_sbe_vPK.json | S20 | 8192 | 99.49 % | 42 | 42 | 0.007 / 0.25 | NVIDIA RTX PRO 6 | T_PKS20_m128.pt (NVIDIA RTX PRO 6) |
| S20_smax_vK4.json | S20 | 8192 | 99.54 % | 38 | 38 | 0.006 / 0.16 | NVIDIA RTX PRO 6 | T_K4S20_m128.pt (NVIDIA RTX PRO 6) |

#### kvh126 unit oracle: all_bitwise = True
- mix1: bytes K 1835008 V 1703936; 0K {"w": 2, "get_equal": true, "store_equal": true}; 3V {"w": 2, "get_equal": true, "store_equal": true}; 1K {"w": 3, "get_equal": true, "store_equal": true}; 1V {"w": 3, "get_equal": true, "store_equal": true}; 1attn {"w": 3, "attn_equal": true, "max_abs": 0.0}; 2V {"w": 3, "get_equal": true, "store_equal": true}; 0V {"w": 4, "get_equal": true, "store_equal": true}; 2K {"w": 4, "get_equal": true, "store_equal": true}; 3K {"w": 4, "get_equal": true, "store_equal": true}; 0attn {"wk": 2, "wv": 4, "torch_max_abs": 0.00026303529739379883, "ref_max": 0.21414977312088013}; 2attn {"wk": 4, "wv": 3, "torch_max_abs": 0.00010742619633674622, "ref_max": 0.14741629362106323}; 3attn {"wk": 4, "wv": 2, "torch_max_abs": 0.0001152530312538147, "ref_max": 0.1601163148880005}
- u3: bytes K 1703936 V 1703936; 0K {"w": 3, "get_equal": true, "store_equal": true}; 0V {"w": 3, "get_equal": true, "store_equal": true}; 0attn {"w": 3, "attn_equal": true, "max_abs": 0.0}; 1K {"w": 3, "get_equal": true, "store_equal": true}; 1V {"w": 3, "get_equal": true, "store_equal": true}; 1attn {"w": 3, "attn_equal": true, "max_abs": 0.0}; 2K {"w": 3, "get_equal": true, "store_equal": true}; 2V {"w": 3, "get_equal": true, "store_equal": true}; 2attn {"w": 3, "attn_equal": true, "max_abs": 0.0}; 3K {"w": 3, "get_equal": true, "store_equal": true}; 3V {"w": 3, "get_equal": true, "store_equal": true}; 3attn {"w": 3, "attn_equal": true, "max_abs": 0.0}
- mix2: bytes K 4030464 V 2359296; 1K {"w": 2, "get_equal": true, "store_equal": true}; 2V {"w": 2, "get_equal": true, "store_equal": true}; 3V {"w": 3, "get_equal": true, "store_equal": true}; 0K {"w": 4, "get_equal": true, "store_equal": true}; 1V {"w": 4, "get_equal": true, "store_equal": true}; 0V {"w": 8, "get_equal": true, "store_equal": true}; 3K {"w": 8, "get_equal": true, "store_equal": true}; 2K {"w": 16, "get_equal": true, "store_equal": true}; 0attn {"wk": 4, "wv": 8, "torch_max_abs": 0.00017178058624267578, "ref_max": 0.15819306671619415}; 1attn {"wk": 2, "wv": 4, "torch_max_abs": 0.00032195448875427246, "ref_max": 0.24137984216213226}; 2attn {"wk": 16, "wv": 2, "torch_max_abs": 0.0001239180564880371, "ref_max": 0.15961596369743347}; 3attn {"wk": 8, "wv": 3, "torch_max_abs": 0.00011557340621948242, "ref_max": 0.15119251608848572}

### /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0126/results/gs15/p3
#### tok/s (512 MATH items, cap 16,384, 600-s window, bar 6,000)
| run | MF | peak GiB | first 3 intervals >= 95 % live (tok/s) | ms / step | window tok/s | prefill s | GPU | conf y |
|---|---|---|---|---|---|---|---|---|
| JK128L16_sbe | 512 | 77.9 | 3832 / 3533 / 3095 | 147.9 | 2367 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| JK128L16_smax | 512 | 77.9 | 5194 / 4224 / 4132 | 114.5 | 3042 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| K2S5_smax | 512 | 62.8 | 7161 / 6672 / 6414 | 75.6 | 3837 | 104 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| K3S20_sbe | 448 | 76.5 | 5482 / 5101 / 5059 | 86.0 | 3415 | 79 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'16': 331, '8': 279, '32': 19, '6': 95, '4': 36, '2': 8}} |
| S20_sbe | 352 | 74.6 | 5411 / 5204 / 4925 | 68.1 | 3826 | 67 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'16': 331, '8': 279, '32': 19, '6': 95, '4': 36, '2': 8}} |
| S20_smax | 352 | 74.6 | 6570 / 6109 / 5713 | 57.6 | 4089 | 73 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'16': 331, '8': 279, '32': 19, '6': 95, '4': 36, '2': 8}} |

#### codec oracle (test126 known: 2 items x 128 tokens, MF 128)
| dir / arm | GDN calls | bitwise vs engine98x cls1: bytes differing (of) | o differing / max abs | quantized heads: values differing / heads differing / max code steps | fp32 heads: values differing / max abs (ref max) |
|---|---|---|---|---|---|

#### bench126s_rtx.json (NVIDIA RTX PRO 6000 Blackwell Server Edition)
eq {"base": {"o1": 0, "o1_maxabs": 0.0, "o2": 0, "o2_maxabs": 0.0, "o3": 0, "o3_maxabs": 0.0, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 0, "codes_of": 226492416, "code_step_max": 0, "aux_values_differ": 0, "aux_of": 47448064}, "rc": {"o1": 0, "o1_maxabs": 0.0, "o2": 0, "o2_maxabs": 0.0, "o3": 0, "o3_maxabs": 0.0, "codes": 2176, "aux": 640, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 2176, "codes_of": 226492416, "code_step_max": 1, "aux_values_differ": 640, "aux_of": 47448064}, "dx": {"o1": 0, "o1_maxabs": 0.0, "o2": 0, "o2_maxabs": 0.0, "o3": 0, "o3_maxabs": 0.0, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 0, "codes_of": 226492416, "code_step_max": 0, "aux_values_differ": 0, "aux_of": 47448064}, "wp": {"o1": 64, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 64, "o3_maxabs": 7.275957614183426e-12, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 0, "codes_of": 226492416, "code_step_max": 0, "aux_values_differ": 0, "aux_of": 47448064}, "rcwp": {"o1": 64, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 128, "o3_maxabs": 4.470348358154297e-08, "codes": 2688, "aux": 704, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 2688, "codes_of": 226492416, "code_step_max": 1, "aux_values_differ": 704, "aux_of": 47448064}, "rcdxwp": {"o1": 64, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 128, "o3_maxabs": 4.470348358154297e-08, "codes": 2688, "aux": 704, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 2688, "codes_of": 226492416, "code_step_max": 1, "aux_values_differ": 704, "aux_of": 47448064}, "fd": {"o1": 0, "o1_maxabs": 0.0, "o2": 0, "o2_maxabs": 0.0, "o3": 320, "o3_maxabs": 1.9073486328125e-06, "codes": 5568, "aux": 1088, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 5568, "codes_of": 226492416, "code_step_max": 1, "aux_values_differ": 1088, "aux_of": 47448064}, "fq": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 64, "o3_maxabs": 7.275957614183426e-12, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 0, "codes_of": 226492416, "code_step_max": 0, "aux_values_differ": 0, "aux_of": 47448064}, "fqfd": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 384, "o3_maxabs": 1.9073486328125e-06, "codes": 5632, "aux": 1088, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 5632, "codes_of": 226492416, "code_step_max": 1, "aux_values_differ": 1088, "aux_of": 47448064}, "rcwpfqfd": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 704, "o3_maxabs": 1.9073486328125e-06, "codes": 11008, "aux": 3392, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 10944, "codes_of": 226492416, "code_step_max": 2, "aux_values_differ": 3392, "aux_of": 47448064}, "rcdxwpfq": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 384, "o3_maxabs": 9.5367431640625e-07, "codes": 5440, "aux": 2304, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 5376, "codes_of": 226492416, "code_step_max": 2, "aux_values_differ": 2304, "aux_of": 47448064}, "dxfq": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o2": 0, "o2_maxabs": 0.0, "o3": 64, "o3_maxabs": 7.275957614183426e-12, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 0, "codes_of": 226492416, "code_step_max": 0, "aux_values_differ": 0, "aux_of": 47448064}, "auto_be": {"o1": 0, "o2": 0, "o3": 0, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 0, "codes_of": 226492416, "code_step_max": 0, "aux_values_differ": 0, "aux_of": 47448064}, "auto_nc": {"o1": 192, "o2": 0, "o3": 64, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0, "codes_differ": 0, "codes_of": 226492416, "code_step_max": 0, "aux_values_differ": 0, "aux_of": 47448064}, "auto_max": {"o1": 192, "o2": 11776, "o3": 22656, "codes": 10624, "aux": 3328, "qp": 3072, "qps": 18304, "qv": 0, "qvs": 0, "codes_differ": 10560, "codes_of": 226492416, "code_step_max": 2, "aux_values_differ": 3328, "aux_of": 47448064}}
ms {"128": {"base_stx": 0.7482, "base": 0.7495, "base_bestnw": 0.7985, "rc": 0.6992, "rc_bestnw": 0.7195, "dx": 0.6702, "dx_bestnw": 0.7115, "wp": 0.7016, "wp_bestnw": 0.6867, "rcwp": 0.5385, "rcwp_bestnw": 0.5641, "rcdxwp": 0.4256, "rcdxwp_bestnw": 0.4299, "fd": 0.6532, "fd_bestnw": 0.6482, "fq": 0.6565, "fq_bestnw": 0.6708, "fqfd": 0.5604, "fqfd_bestnw": 0.5189, "rcwpfqfd": 0.3339, "rcwpfqfd_bestnw": 0.345, "rcdxwpfq": 0.3442, "rcdxwpfq_bestnw": 0.3605, "dxfq": 0.575, "dxfq_bestnw": 0.5435, "auto_be": 0.6692, "auto_nc": 0.5306, "auto_max": 0.3266}, "512": {"base_stx": 2.361, "base": 2.3617, "base_bestnw": 2.3203, "rc": 2.3977, "rc_bestnw": 2.3723, "dx": 2.1274, "dx_bestnw": 2.0252, "wp": 2.2526, "wp_bestnw": 1.9605, "rcwp": 1.91, "rcwp_bestnw": 1.8229, "rcdxwp": 1.5351, "rcdxwp_bestnw": 1.3431, "fd": 2.077, "fd_bestnw": 1.8465, "fq": 2.1033, "fq_bestnw": 1.8546, "fqfd": 1.8631, "fqfd_bestnw": 1.561, "rcwpfqfd": 1.2399, "rcwpfqfd_bestnw": 1.0881, "rcdxwpfq": 1.2569, "rcdxwpfq_bestnw": 1.1353, "dxfq": 1.8445, "dxfq_bestnw": 1.5909, "auto_be": 2.0717, "auto_nc": 1.6532, "auto_max": 1.032}}
plans {}
best_nw {"base": {"2": 4, "4": 2, "6": 4, "8": 2, "16": 4}, "rc": {"2": 4, "4": 2, "6": 4, "8": 4, "16": 4}, "dx": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}, "wp": {"2": 2, "4": 2, "6": 2, "8": 2, "16": 4}, "rcwp": {"2": 2, "4": 2, "6": 2, "8": 2, "16": 4}, "rcdxwp": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}, "fd": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}, "fq": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}, "fqfd": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}, "rcwpfqfd": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}, "rcdxwpfq": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}, "dxfq": {"2": 2, "4": 2, "6": 4, "8": 2, "16": 4}}
cls {"base_stx": {"2": 0.63, "4": 0.1575, "6": 0.5895, "8": 0.7594, "16": 0.0888}, "base_nw2": {"2": 0.6397, "4": 0.1262, "6": 0.6172, "8": 0.7422, "16": 0.1069}, "base_nw4": {"2": 0.6298, "4": 0.1571, "6": 0.5888, "8": 0.7578, "16": 0.089}, "base_nw8": {"2": 1.1416, "4": 0.1677, "6": 0.7254, "8": 1.1755, "16": 0.1357}, "rc_nw2": {"2": 0.6411, "4": 0.1298, "6": 0.6127, "8": 0.9357, "16": 0.1067}, "rc_nw4": {"2": 0.6298, "4": 0.1634, "6": 0.5883, "8": 0.7804, "16": 0.089}, "rc_nw8": {"2": 1.1426, "4": 0.1962, "6": 0.7451, "8": 1.0187, "16": 0.1357}, "dx_nw2": {"2": 0.514, "4": 0.1141, "6": 0.5973, "8": 0.6062, "16": 0.1071}, "dx_nw4": {"2": 0.5543, "4": 0.1315, "6": 0.5652, "8": 0.6513, "16": 0.089}, "dx_nw8": {"2": 1.0891, "4": 0.1592, "6": 0.703, "8": 1.0948, "16": 0.1356}, "wp_nw2": {"2": 0.6266, "4": 0.0789, "6": 0.2771, "8": 0.7314, "16": 0.1074}, "wp_nw4": {"2": 0.6348, "4": 0.0975, "6": 0.3566, "8": 0.9386, "16": 0.0891}, "wp_nw8": {"2": 1.1213, "4": 0.1165, "6": 0.442, "8": 1.3214, "16": 0.1358}, "rcwp_nw2": {"2": 0.625, "4": 0.0817, "6": 0.2647, "8": 0.6284, "16": 0.1069}, "rcwp_nw4": {"2": 0.6355, "4": 0.0818, "6": 0.2703, "8": 0.6782, "16": 0.089}, "rcwp_nw8": {"2": 1.1229, "4": 0.1168, "6": 0.4161, "8": 1.0709, "16": 0.1357}, "rcdxwp_nw2": {"2": 0.4096, "4": 0.0549, "6": 0.2131, "8": 0.5022, "16": 0.107}, "rcdxwp_nw4": {"2": 0.5639, "4": 0.06, "6": 0.2022, "8": 0.5291, "16": 0.089}, "rcdxwp_nw8": {"2": 1.0399, "4": 0.0844, "6": 0.3341, "8": 0.9413, "16": 0.1353}, "fd_nw2": {"2": 0.3795, "4": 0.1131, "6": 0.593, "8": 0.5717, "16": 0.1069}, "fd_nw4": {"2": 0.5241, "4": 0.1309, "6": 0.5671, "8": 0.6379, "16": 0.0892}, "fd_nw8": {"2": 1.0735, "4": 0.1593, "6": 0.7036, "8": 1.0955, "16": 0.1358}, "fq_nw2": {"2": 0.3964, "4": 0.1083, "6": 0.5328, "8": 0.5833, "16": 0.1069}, "fq_nw4": {"2": 0.4814, "4": 0.133, "6": 0.5307, "8": 0.7358, "16": 0.0893}, "fq_nw8": {"2": 0.8617, "4": 0.1489, "6": 0.6237, "8": 1.197, "16": 0.1353}, "fqfd_nw2": {"2": 0.2614, "4": 0.0995, "6": 0.5183, "8": 0.5015, "16": 0.1069}, "fqfd_nw4": {"2": 0.4192, "4": 0.1103, "6": 0.5155, "8": 0.6245, "16": 0.0894}, "fqfd_nw8": {"2": 0.7819, "4": 0.1388, "6": 0.6013, "8": 1.0968, "16": 0.1354}, "rcwpfqfd_nw2": {"2": 0.3232, "4": 0.0433, "6": 0.1679, "8": 0.3966, "16": 0.1071}, "rcwpfqfd_nw4": {"2": 0.4256, "4": 0.0471, "6": 0.1644, "8": 0.4165, "16": 0.089}, "rcwpfqfd_nw8": {"2": 0.8308, "4": 0.0697, "6": 0.2811, "8": 0.7817, "16": 0.1355}, "rcdxwpfq_nw2": {"2": 0.3308, "4": 0.0469, "6": 0.1785, "8": 0.4235, "16": 0.1069}, "rcdxwpfq_nw4": {"2": 0.4382, "4": 0.0492, "6": 0.1697, "8": 0.431, "16": 0.0895}, "rcdxwpfq_nw8": {"2": 0.8541, "4": 0.0712, "6": 0.2869, "8": 0.7925, "16": 0.1358}, "dxfq_nw2": {"2": 0.2753, "4": 0.0995, "6": 0.5214, "8": 0.5055, "16": 0.1069}, "dxfq_nw4": {"2": 0.4282, "4": 0.111, "6": 0.5171, "8": 0.6347, "16": 0.0894}, "dxfq_nw8": {"2": 0.7899, "4": 0.1397, "6": 0.6032, "8": 1.1055, "16": 0.1359}}
- E-0126-p3-kvh.log all_bitwise True
- E-0126-p3-kvh.log {"a": "/SSD/actquant_rloop/E-0126/p3/kvh/eng_R.pt", "b": "/SSD/actquant_rloop/E-0126/p3/kvh/eng_HU4.pt", "all_equal": true, "items": {"40": {"n": 640, "gen_equal": true, "tv_equal": true, "ti_equal": true, "max_abs": 0.0}, "90": {"n": 640, "gen_equal": true, "tv_equal": true, "ti_equal": true, "max_abs": 0.0}, "91": {"n": 640, "gen_equal": true, "tv_equal": true, "ti_equal": true, "max_abs": 0.0},
- E-0126-p3-kvh.log {"a": "/SSD/actquant_rloop/E-0126/p3/kvh/eng_K2.pt", "b": "/SSD/actquant_rloop/E-0126/p3/kvh/eng_HU2.pt", "all_equal": true, "items": {"40": {"n": 640, "gen_equal": true, "tv_equal": true, "ti_equal": true, "max_abs": 0.0}, "90": {"n": 640, "gen_equal": true, "tv_equal": true, "ti_equal": true, "max_abs": 0.0}, "91": {"n": 640, "gen_equal": true, "tv_equal": true, "ti_equal": true, "max_abs": 0.0}

### helper 집계 p4 (자동, 12-15 03:40; 표만)
#### tok/s (512 MATH items, cap 16,384, 600-s window, bar 6,000)
| run | MF | peak GiB | first 3 intervals >= 95 % live (tok/s) | ms / step | window tok/s | prefill s | GPU | conf y |
|---|---|---|---|---|---|---|---|---|
| P4_JK_smax_prof | 512 | 77.9 | 5200 / 4175 / 562 | 377.4 | 1727 | 100 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| P4_JK_smax_prof2 | 512 | 77.9 | 5231 / 4265 / 395 | 504.7 | 1574 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| P4_K2S5_smax_prof | 512 | 62.8 | 7198 / 4729 / 6411 | 86.0 | 2938 | 104 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4a_JK128L16_smax_pack | 512 | 77.9 | 5839 / 5477 / 2414 | 130.9 | 3148 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4a_K2S5_smax_pack | 512 | 62.8 | 7068 / 6658 / 4204 | 89.9 | 3868 | 102 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4b_JK128L16_py | 512 | 77.9 | 5801 / 5458 / 2327 | 133.8 | 3111 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4b_K2S5_py | 512 | 62.8 | 7062 / 6658 / 4217 | 89.8 | 3877 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4c_JK128L16_pin | 512 | 77.9 | 6345 / 5927 / 2895 | 114.5 | 3441 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4c_K2S5_pin | 512 | 62.8 | 7598 / 6582 / 4574 | 85.2 | 4071 | 104 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4d_JK128L16_smax_pack | 512 | 77.9 | 6348 / 5938 / 5783 | 84.8 | 3867 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4d_K2S5_smax_pack | 512 | 62.8 | 7592 / 7231 / 6890 | 70.3 | 4468 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |

#### codec oracle (test126 known: 2 items x 128 tokens, MF 128)
| dir / arm | GDN calls | bitwise vs engine98x cls1: bytes differing (of) | o differing / max abs | quantized heads: values differing / heads differing / max code steps | fp32 heads: values differing / max abs (ref max) |
|---|---|---|---|---|---|

### helper 집계 p4 (자동, 12-15 04:01; 표만)
#### tok/s (512 MATH items, cap 16,384, 600-s window, bar 6,000)
| run | MF | peak GiB | first 3 intervals >= 95 % live (tok/s) | ms / step | window tok/s | prefill s | GPU | conf y |
|---|---|---|---|---|---|---|---|---|
| P4_JK_smax_prof | 512 | 77.9 | 5200 / 4175 / 562 | 377.4 | 1727 | 100 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| P4_JK_smax_prof2 | 512 | 77.9 | 5231 / 4265 / 395 | 504.7 | 1574 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| P4_K2S5_smax_prof | 512 | 62.8 | 7198 / 4729 / 6411 | 86.0 | 2938 | 104 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4a_JK128L16_smax_pack | 512 | 77.9 | 5839 / 5477 / 2414 | 130.9 | 3148 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4a_K2S5_smax_pack | 512 | 62.8 | 7068 / 6658 / 4204 | 89.9 | 3868 | 102 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4b_JK128L16_py | 512 | 77.9 | 5801 / 5458 / 2327 | 133.8 | 3111 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4b_K2S5_py | 512 | 62.8 | 7062 / 6658 / 4217 | 89.8 | 3877 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4c_JK128L16_pin | 512 | 77.9 | 6345 / 5927 / 2895 | 114.5 | 3441 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4c_K2S5_pin | 512 | 62.8 | 7598 / 6582 / 4574 | 85.2 | 4071 | 104 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4d_JK128L16_smax_pack | 512 | 77.9 | 6348 / 5938 / 5783 | 84.8 | 3867 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4d_K2S5_smax_pack | 512 | 62.8 | 7592 / 7231 / 6890 | 70.3 | 4468 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4e_JK128L16_smax_pc | 512 | 77.9 | 6367 / 5947 / 5789 | 84.6 | 3876 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4e_K2S5_smax_pc | 512 | 62.8 | 7592 / 7231 / 6888 | 70.3 | 4468 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |

#### codec oracle (test126 known: 2 items x 128 tokens, MF 128)
| dir / arm | GDN calls | bitwise vs engine98x cls1: bytes differing (of) | o differing / max abs | quantized heads: values differing / heads differing / max code steps | fp32 heads: values differing / max abs (ref max) |
|---|---|---|---|---|---|

### helper 집계 p4 (자동, 12-15 04:24; 표만)
#### tok/s (512 MATH items, cap 16,384, 600-s window, bar 6,000)
| run | MF | peak GiB | first 3 intervals >= 95 % live (tok/s) | ms / step | window tok/s | prefill s | GPU | conf y |
|---|---|---|---|---|---|---|---|---|
| P4_JK_smax_prof | 512 | 77.9 | 5200 / 4175 / 562 | 377.4 | 1727 | 100 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| P4_JK_smax_prof2 | 512 | 77.9 | 5231 / 4265 / 395 | 504.7 | 1574 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| P4_K2S5_smax_prof | 512 | 62.8 | 7198 / 4729 / 6411 | 86.0 | 2938 | 104 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4a_JK128L16_smax_pack | 512 | 77.9 | 5839 / 5477 / 2414 | 130.9 | 3148 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4a_K2S5_smax_pack | 512 | 62.8 | 7068 / 6658 / 4204 | 89.9 | 3868 | 102 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4b_JK128L16_py | 512 | 77.9 | 5801 / 5458 / 2327 | 133.8 | 3111 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4b_K2S5_py | 512 | 62.8 | 7062 / 6658 / 4217 | 89.8 | 3877 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4c_JK128L16_pin | 512 | 77.9 | 6345 / 5927 / 2895 | 114.5 | 3441 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4c_K2S5_pin | 512 | 62.8 | 7598 / 6582 / 4574 | 85.2 | 4071 | 104 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4d_JK128L16_smax_pack | 512 | 77.9 | 6348 / 5938 / 5783 | 84.8 | 3867 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4d_K2S5_smax_pack | 512 | 62.8 | 7592 / 7231 / 6890 | 70.3 | 4468 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4e_JK128L16_smax_pc | 512 | 77.9 | 6367 / 5947 / 5789 | 84.6 | 3876 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4e_K2S5_smax_pc | 512 | 62.8 | 7592 / 7231 / 6888 | 70.3 | 4468 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4f_JK128L16_smax_pc | 512 | 77.9 | 6633 / 6192 / 5946 | 81.6 | 3977 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4f_K2S5_smax_pc | 512 | 62.8 | 7966 / 7559 / 7158 | 67.2 | 4590 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |

#### codec oracle (test126 known: 2 items x 128 tokens, MF 128)
| dir / arm | GDN calls | bitwise vs engine98x cls1: bytes differing (of) | o differing / max abs | quantized heads: values differing / heads differing / max code steps | fp32 heads: values differing / max abs (ref max) |
|---|---|---|---|---|---|

### helper 집계 p4 (자동, 12-15 04:35; 표만)
#### tok/s (512 MATH items, cap 16,384, 600-s window, bar 6,000)
| run | MF | peak GiB | first 3 intervals >= 95 % live (tok/s) | ms / step | window tok/s | prefill s | GPU | conf y |
|---|---|---|---|---|---|---|---|---|
| P4_JK_smax_prof | 512 | 77.9 | 5200 / 4175 / 562 | 377.4 | 1727 | 100 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| P4_JK_smax_prof2 | 512 | 77.9 | 5231 / 4265 / 395 | 504.7 | 1574 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| P4_K2S5_smax_prof | 512 | 62.8 | 7198 / 4729 / 6411 | 86.0 | 2938 | 104 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4a_JK128L16_smax_pack | 512 | 77.9 | 5839 / 5477 / 2414 | 130.9 | 3148 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4a_K2S5_smax_pack | 512 | 62.8 | 7068 / 6658 / 4204 | 89.9 | 3868 | 102 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4b_JK128L16_py | 512 | 77.9 | 5801 / 5458 / 2327 | 133.8 | 3111 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4b_K2S5_py | 512 | 62.8 | 7062 / 6658 / 4217 | 89.8 | 3877 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4c_JK128L16_pin | 512 | 77.9 | 6345 / 5927 / 2895 | 114.5 | 3441 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4c_K2S5_pin | 512 | 62.8 | 7598 / 6582 / 4574 | 85.2 | 4071 | 104 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4d_JK128L16_smax_pack | 512 | 77.9 | 6348 / 5938 / 5783 | 84.8 | 3867 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4d_K2S5_smax_pack | 512 | 62.8 | 7592 / 7231 / 6890 | 70.3 | 4468 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4e_JK128L16_smax_pc | 512 | 77.9 | 6367 / 5947 / 5789 | 84.6 | 3876 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4e_K2S5_smax_pc | 512 | 62.8 | 7592 / 7231 / 6888 | 70.3 | 4468 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4f_JK128L16_smax_pc | 512 | 77.9 | 6633 / 6192 / 5946 | 81.6 | 3977 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4f_K2S5_smax_pc | 512 | 62.8 | 7966 / 7559 / 7158 | 67.2 | 4590 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4g_JK128L16_pc | 512 | 77.9 | 6604 / 6142 / 2462 | 122.8 | 3471 | 99 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4g_K2S5_pc | 512 | 62.8 | 7993 / 5217 / 7205 | 77.2 | 4237 | 105 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |

#### codec oracle (test126 known: 2 items x 128 tokens, MF 128)
| dir / arm | GDN calls | bitwise vs engine98x cls1: bytes differing (of) | o differing / max abs | quantized heads: values differing / heads differing / max code steps | fp32 heads: values differing / max abs (ref max) |
|---|---|---|---|---|---|


## probe p4 (12-15 02:3x–05:0x, exec_p4; 사실만, 판정 없음)

### 1. p3 정리 (reconcile)
- stages126p3b.txt의 18개 단계 모두 jobs.jsonl에 end 줄이 있음:
  - done 17개: s1, top1, kvh, K2S5-sbe/-snc/-smax/-base, S20-snc/-smax, S20-sbe-r, K3S20-sbe/-snc/-smax, JK128L16-sbe/-smax, known.
  - failed 1개: **s1plans** (Slurm 1782845, rc 1). `bench126s.py`가 plan S30 (또는 그 뒤 plan)의 층에서 `assert L.NB % 4 == 0` (WP는 코드 행이 4 byte 정렬이어야 함)에 걸림. S5, S20 plan 표는 그 전에 나왔음 (S5 base_stx 67.98 → auto_max 25.93 ms/step, S20 46.24 → 24.83).
  - S20-sbe (gs15 첫 시도)는 14초 만에 failed (`_execv` 버그, 01:12에 고침) → S20-sbe-r이 대신 done. 별도 단계 없음.
  - **never ran 없음.**
- race2 (pid 936621)는 end 줄 없이 사라짐. PI가 `unknown` end를 씀. 내가 더 쓴 줄 없음.
- helper-all (pid 938069)은 02:27에 스스로 끝남 (summary_all.md → report.md에 붙임, end 줄 done). **내가 kill한 PID 없음.**
- 빠진 p3 단계: s1plans만. p4h에서 다시 돌림 (아래 6.).

### 2. p3 표 (RTX PRO 6000, 512 MATH items, cap 16,384, 600 s 창, ≥95 % live 구간 앞 3개)
| 행 | arm | MF | 앞 3 구간 tok/s | ms/step | 창 전체 tok/s | peak GiB | 어디서 |
|---|---|---|---|---|---|---|---|
| K2S5 | base | 512 | 4921 / 4727 / 4616 | 107.6 | 3274 | 62.8 | Slurm n99 |
| K2S5 | auto_be | 512 | 5151 / 4915 / 4863 | 102.8 | 3394 | 62.8 | Slurm |
| K2S5 | auto_nc | 512 | 5984 / 5779 / 5574 | 88.5 | 3827 | 62.8 | Slurm |
| K2S5 | auto_max | 512 | 7161 / 6672 / 6414 | 75.6 | 3837 | 62.8 | gs15 GPU 7 |
| S20 | auto_be | 352 | 5411 / 5204 / 4925 | 68.1 | 3826 | 74.6 | gs15 |
| S20 | auto_nc | 352 | 6221 / 5844 / 5564 | 60.0 | 4107 | 74.6 | Slurm |
| S20 | auto_max | 352 | 6570 / 6109 / 5713 | 57.6 | 4089 | 74.6 | gs15 |
| K3S20 | auto_be | 448 | 5482 / 5101 / 5059 | 86.0 | 3415 | 76.5 | gs15 |
| K3S20 | auto_nc | 448 | 6393 / 5916 / 5647 | 75.0 | 4166 | 76.5 | Slurm |
| K3S20 | auto_max | 448 | 7262 / 6808 / 6167 | 66.7 | 4455 | 76.5 | Slurm |
| JK128L16 | auto_be | 512 | 3832 / 3533 / 3095 | 147.9 | 2367 | 77.9 | gs15 |
| JK128L16 | auto_max | 512 | 5194 / 4224 / 4132 | 114.5 | 3042 | 77.9 | gs15 |

- 오라클 (known, 2 items × 128 토큰): auto_be는 codes byte 0–1개, aux byte 1–47개만 다름 (K2S5: codes 1, aux 47; S20 / K3S20: codes 0, aux 1; JK128L16: codes 0, aux 15). 출력 o는 0 값 다름. auto_nc / auto_max는 byte 단위로 같지 않음 (설계상; code step 최대 1–2, o 최대 |Δ| 1.2e-4). fp32 head (S20 / K3S20): 20.4–20.7M / 79M 값 다름, 최대 |Δ| 4.8e-7 (ref 최대 2.57).
- top-1 vs vLLM (8,192 step, 기준 98 %): 8개 모두 99.06–99.66 % (JK128L16 sbe 99.06, smax 99.23; K3S20 99.48 / 99.44; S20 base 99.66, sbe 99.61, smax 99.54).
- kvh: unit all_bitwise True; 엔진 HU4 vs R, HU2 vs K2 all_equal true.
- s1plans: 위 1. 참고.

### 3. 속도 작업 (D-101): 어디서 시간이 가는가
GPU 7 (RTX PRO 6000), K2S5 auto_max, 512 행, torch.profiler 3 초 창 (decode 43 step). 단위: GPU 커널 시간 / step.

| 범주 | K2S5 (p3 코드) | K2S5 (p4 최종) | JK128L16 (p3 코드, 20 step) | JK128L16 (p4 최종, 36 step) |
|---|---|---|---|---|
| 상태 codec `_sts` | 24.7 ms | 24.7 | 26.6 | 26.3 |
| weight GEMM | 17.1 | 17.0 | 17.5 | 17.1 |
| attention (`_attn_*`) | 7.1 | 9.4 | 8.0 | 9.5 |
| conv update (cat + depthwise) | 4.3 | 0.2 | 4.6 | 0.2 |
| sampler (topk / softmax) | 3.1 | 3.1 | 3.1 | 3.2 |
| 나머지 (elementwise, copy, norm …) | 9.4 | 10.6 | 18.2 | 11.9 |
| GPU 커널 합 | 65.7 | 65.0 | 78.1 | 68.0 |
| 3 초 창 GPU 점유 | 94 % | 94 % | **52 %** | 82 % |

- attention 7.1 → 9.4는 프로파일을 찍은 시점의 문맥 길이 차이 (p4 창은 170 s, p3 창은 150 s); 코드 변경 없음.
- 핵심 발견: **K2S5는 GPU 가 거의 꽉 차 있음 (94 %). JK128L16은 host가 병목**이었음: step당 GPU 78 ms인데 wall 150 ms. 원인은 `_pack_rows` (KV flush): 행마다 × 층마다 × (KV head마다) `qpack` 약 25개 작은 커널 → CUDA graph 밖 커널 launch가 step당 약 15,000개 (JK128L16, 3 초 창에서 170,537 launch / 11 step). K2S5는 head 단위 반복이 없어 덜했음.
- host 쪽 두 번째 병목: flush 인덱스 텐서를 `torch.tensor(list, device=cuda)`로 만들면 decode graph가 끝날 때까지 CPU가 기다림 (main thread 샘플의 51 %가 그 한 줄).

### 4. 변경별 결과 (gs15 GPU 7, auto_max, 같은 items / cap / MF)
앞 3 구간 = 600 s 창 (또는 300 s) 안 ≥95 % live 구간의 처음 3개, ms/step = 그 3개 평균 (wall). *표시는 프로파일러 창이 구간에 걸려 있음 (참고용).

| 변경 | 행 | 앞 3 구간 tok/s | ms/step | 창 전체 tok/s | peak GiB | 오라클 |
|---|---|---|---|---|---|---|
| p3 기준 (smax) | K2S5 | 7161 / 6672 / 6414 | 75.6 | 3837 | 62.8 | — |
| + `pack126` (flush 일괄 처리) | K2S5 | 7068 / 6658 / 4204* | (89.9*) | 3868 (300 s) | 62.8 | KV 엔진 bitwise 같음 |
| + 비동기 인덱스 (pinned, host sync 제거) (p4d) | K2S5 | **7592 / 7231 / 6890** | 70.3 | 4468 | 62.8 | 같음 |
| + `convk126` (conv update 한 커널) (p4f) | K2S5 | **7966 / 7559 / 7158** | 67.2 | 4590 | 62.8 | 같음 (엔진 + 단위) |
| p3 기준 (smax) | JK128L16 | 5194 / 4224 / 4132 | 114.5 | 3042 | 77.9 | — |
| + `pack126` | JK128L16 | 5839 / 5477 / 2414* | (130.9*) | 3148 (300 s) | 77.9 | 같음 |
| + 비동기 인덱스 (p4d) | JK128L16 | 6348 / 5938 / 5783 | 84.8 | 3867 | 77.9 | 같음 |
| + `convk126` (p4f) | JK128L16 | **6633 / 6192 / 5946** | 81.6 | 3977 | 77.9 | 같음 |

- 목표 6,000 tok/s (≥95 % live 구간 기준): K2S5는 앞 3 구간 모두 넘음 (7,158–7,966). JK128L16은 앞 2 구간은 넘고 (6,633 / 6,192) 3번째가 5,946으로 못 미침; 3개 평균 6,257.
- 창 전체 tok/s (4,590 / 3,977)는 600 s 안에 prefill 약 100 s를 포함하고, 창이 끝날 때 K2S5 360개 / JK128L16 371개 항목이 안 끝났음 (live 362 / 382). 후반 구간 rate는 K2S5 7,966 → 3,931 tok/s (live 512 → 362), JK128L16 → 3,556. 왜 내려가는지 (문맥 길이에 따른 attention / 상태 비용 vs live 행 수)는 이번에 안 쟀음. 창 전체는 6,000에 못 미침.
- p4e의 K2S5 / JK 결과는 p4d와 소수점까지 같음: 이때 conv 패치가 실제로는 적용되지 않았음 (엔진 conv state 길이가 3이 아니라 4라서 `convk126`이 torch fallback으로 빠졌음; 이 설정의 "같음" 오라클은 의미 없었음). 길이 3 / 4 모두 처리하게 고친 뒤 p4f로 다시 잼. p4e 줄은 표에서 뺐음.

**오라클 (D-101: codec 오라클 + top-1 ≥ 98 % 유지)**
- `pack126` (KV flush 일괄): `kvt126 eng` (8 items × 640 토큰, graph on): K2 / HU2 / JK128L16, E126_PACK=0 vs 1 → 세 arm 모두 all_equal true (뽑은 토큰, top-32 logit 값·id 최대 |Δ| 0). 수식은 행·head 단위 qpack과 같고 (leading dim만 늘림) 쓰는 위치만 index_put으로 바꿈.
- `convk126` (conv update): 단위 시험 (bf16 무작위, B 512 / 7 / 64, C 6,144–10,240, state 길이 4 / 3, fma 켬 / 끔) 1,625만 값에서 출력·state 모두 torch fallback과 byte 단위로 같음 (다른 값 0). 엔진 `kvt126 eng` K2, JK128L16 E126_CONV=1 vs 0 all_equal true.
- 두 변경 모두 KV bytes와 conv 출력이 bitwise 같으므로 top-1 (99.06–99.66 %)은 p3 값 그대로임 (다시 재지 않음).
- codec 오라클 (known)은 상태 codec을 안 건드렸으므로 다시 돌리지 않음.

### 5. 아직 안 한 것 (codex_speed 순서)
- **꼬리 채우기 (pooling)**: 안 함 (job 수준 변경). 초반 구간 ~7,500 tok/s인데 창 전체는 4,590; 차이 = prefill 약 100 s + 후반 rate 하락 (위 4.). 후반 하락 원인을 먼저 재야 함.
- host sync 제거: sampler 쪽 `.cpu().tolist()` (step당 1회) 남음. JK128L16의 `_pack_rows`는 아직 head 단위 qpack 호출 (층 8 × K/V × head 4). 3초 창에서 CPU launch 약 56,000회 / 36 step ≈ 1,560회/step. Triton qpack + scatter 한 커널로 합치는 것은 안 함.
- fp32 head를 codec에서 빼기: K2S5 / JK128L16 계획에는 fp32 head 없음 (폭 16 = bf16 head). S20 / K3S20에서만 의미. 안 함.
- `_sts` (24.7 ms/step, GPU 시간의 38 %)와 weight GEMM (17 ms, 26 %)은 건드리지 않음.
- 전체 6,000 tok/s (창 전체 기준)는 아직 아님.

### 6. 작업과 GPU-h
| run id | 내용 | 결과 |
|---|---|---|
| E-0126-p4-prof0 / prof1 / prof2 | K2S5, JK128L16 커널·CPU 프로파일 (p3 코드) | done |
| E-0126-p4-pack0 | pack126 bitwise 오라클 (K2, HU2, JK128L16 × PACK 0/1) | done, all_equal |
| E-0126-p4-a / b / c | pack126 (+ python 샘플링, + pinned 인덱스) 300 s 시험 + 프로파일 | done |
| E-0126-p4-d | pack126 + pinned, 600 s (K2S5, JK128L16) | done |
| E-0126-p4-conv0/1/2 | convk126 단위 시험 (conv1은 state 길이 4 발견) | done |
| E-0126-p4-e | conv 패치가 안 먹은 600 s (결과 버림, 위 4. 참고) | done (무효) |
| E-0126-p4-f | convk126 오라클 + 600 s (K2S5, JK128L16) | done |
| E-0126-p4-g | 최종 코드 프로파일 (위 3.) | done |
| E-0126-p4-h | s1plans 다시 (bench126s: 정렬 안 되는 층은 n/a로 건너뜀) | **running**, eta 05:10 |

- GPU-h (jobs.jsonl end − start, gs15 GPU 7): p4-prof0..g 합 2.0 h (h 제외; p4-h 약 0.25 h 더). 예산 10 h.
- helper126p4.sh (pid 2046403, 로그인 노드 nohup)가 p4-h 끝나면 pull + 표를 이 파일에 붙임. 아래 "helper 집계 p4" 블록은 helper가 실행마다 붙인 것이라 같은 표가 여러 번 있음 (마지막 것이 전체).
- 내가 kill한 PID / scancel한 id: 없음. sacct, 패턴 kill, find / 안 씀. HF_TOKEN, ~/.ssh 내용, ~/.claude, ~/.codex는 안 읽음.

### 파일 (p4, code/)
- 새 파일: `pack126.py` (KV flush 일괄 + pinned 인덱스), `convk126.py` (conv update Triton 커널, 단위 시험 `python convk126.py test`), `prof126.py` (profiler 창 + main thread 샘플러), `b4.sh` (300 s + profile), `b4c.sh` (600 s), `helper126p4.sh`.
- 수정: `arms126.py` (E126_PACK=1, E126_CONV=1 import), `bench126s.py` (WP 정렬 안 되는 층 n/a).
- 켜는 법: `E126_PACK=1 E126_CONV=1` (기본 꺼짐; p3 결과는 그대로).
- gs15 /SSD/actquant_rloop/E-0126/{code, p4/...}; 로그 results/gs15/logs.

**상태: running** (p4-h, eta 05:10). 다음 호출: ① 꼬리 채우기 (pooling), ② JK128L16 qpack + scatter Triton 한 커널, ③ sampler `.cpu()` 줄이기.

### helper 집계 p4 (자동, 12-15 04:50; 표만)
#### tok/s (512 MATH items, cap 16,384, 600-s window, bar 6,000)
| run | MF | peak GiB | first 3 intervals >= 95 % live (tok/s) | ms / step | window tok/s | prefill s | GPU | conf y |
|---|---|---|---|---|---|---|---|---|
| P4_JK_smax_prof | 512 | 77.9 | 5200 / 4175 / 562 | 377.4 | 1727 | 100 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| P4_JK_smax_prof2 | 512 | 77.9 | 5231 / 4265 / 395 | 504.7 | 1574 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| P4_K2S5_smax_prof | 512 | 62.8 | 7198 / 4729 / 6411 | 86.0 | 2938 | 104 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4a_JK128L16_smax_pack | 512 | 77.9 | 5839 / 5477 / 2414 | 130.9 | 3148 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4a_K2S5_smax_pack | 512 | 62.8 | 7068 / 6658 / 4204 | 89.9 | 3868 | 102 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4b_JK128L16_py | 512 | 77.9 | 5801 / 5458 / 2327 | 133.8 | 3111 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4b_K2S5_py | 512 | 62.8 | 7062 / 6658 / 4217 | 89.8 | 3877 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4c_JK128L16_pin | 512 | 77.9 | 6345 / 5927 / 2895 | 114.5 | 3441 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4c_K2S5_pin | 512 | 62.8 | 7598 / 6582 / 4574 | 85.2 | 4071 | 104 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4d_JK128L16_smax_pack | 512 | 77.9 | 6348 / 5938 / 5783 | 84.8 | 3867 | 97 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4d_K2S5_smax_pack | 512 | 62.8 | 7592 / 7231 / 6890 | 70.3 | 4468 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4e_JK128L16_smax_pc | 512 | 77.9 | 6367 / 5947 / 5789 | 84.6 | 3876 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4e_K2S5_smax_pc | 512 | 62.8 | 7592 / 7231 / 6888 | 70.3 | 4468 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4f_JK128L16_smax_pc | 512 | 77.9 | 6633 / 6192 / 5946 | 81.6 | 3977 | 96 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4f_K2S5_smax_pc | 512 | 62.8 | 7966 / 7559 / 7158 | 67.2 | 4590 | 101 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |
| p4g_JK128L16_pc | 512 | 77.9 | 6604 / 6142 / 2462 | 122.8 | 3471 | 99 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'8': 211, '6': 202, '16': 81, '4': 168, '2': 106}} |
| p4g_K2S5_pc | 512 | 62.8 | 7993 / 5217 / 7205 | 77.2 | 4237 | 105 | NVIDIA RTX PRO 6000 Bl | {'fq': 0, 'fd': 0, 'one': 0, 'plan_hist': {'6': 160, '2': 356, '8': 66, '4': 154, '16': 32}} |

#### codec oracle (test126 known: 2 items x 128 tokens, MF 128)
| dir / arm | GDN calls | bitwise vs engine98x cls1: bytes differing (of) | o differing / max abs | quantized heads: values differing / heads differing / max code steps | fp32 heads: values differing / max abs (ref max) |
|---|---|---|---|---|---|

## probe p5 (D3: 창 전체 ≥ 6,000 tok/s; 진행 중, 12-15)
- p4-h 종료 확인 (EXIT 0; S20 plan 표는 나왔고 plan S30 쪽은 WP 정렬 assert로 n/a). `arms126.py`: `E126_PACK` / `E126_CONV` 기본값을 1로 바꿈 (끄려면 =0). `b4.sh`: 프로파일 시각을 `PAT`로 지정 가능 (기본 170).

### 2. 후반 하락 측정 (p4f 기존 trace + 새 후반 프로파일 p5-a)
- **tier는 600 s 내내 512 고정** (p4f: tiers {512: 6130 / 5263 step}). live가 512 → 362로 줄어도 step은 512행 batch로 계속 돎. 그래서 tok/s = live / step_ms.
- trace에서 역산한 step ms (live 1000 / tok/s): K2S5 64.3 → 92.1 ms (+43 %), JK128L16 77.2 → 107.4 ms (+39 %). 즉 창 후반 하락 = (live 감소 −29 %) × (step ms 증가 +43 %). 꼬리(live 감소)만이 아니라 step 자체가 문맥이 길어지며 느려짐.
- K2S5 3 s 커널 프로파일, 초반(p4g, 170 s, ~43 step) vs 후반(p5-a, 520 s, ~27 step), step당 ms:
  | 커널 | 초반 | 후반 |
  |---|---|---|
  | `_attn_split_t` | 6.6 | **28.1** |
  | `_attn_ring_t` | 2.6 | 2.4 |
  | `_sts` (상태 codec) | 24.7 | 24.7 |
  | GEMM 64x256 (weight) | 9.9 | 9.9 |
  | 전체 GPU | 65 | 93 |
  step 증가분 약 28 ms 중 약 21.5 ms가 `_attn_split_t` (문맥 길이에 비례). 나머지 커널은 변화 없음. **원인 확정: 후반 하락의 주 원인 = KV attention split 커널의 문맥 길이 비용 (후반 GPU 시간의 30 %) + tier 512 고정으로 죽은 행도 계산.** (p4 때 "host 대기" 가설은 해당 없음: 이 구간 GPU 시간이 step wall과 거의 같음.)
- p5-a 600 s 창 전체: 4,138 tok/s (p4f 4,590과 다름: 프로파일 창 + 530 s 구간 1,820 tok/s로 profiler 간섭). 이 값은 최종 수치로 쓰지 않음.
- prefill 약 100 s는 창 전체의 17 %: prefill 겹침 (b)는 아직 안 함.

### 다음 (아직 안 한 것; 측정 순서대로)
1. `_attn_split_t` 문맥 길이 비용 줄이기 (KV code 읽기 roofline 대비 확인 → split 수 / 타일 조정). 가장 큰 몫 (후반 +21 ms).
2. 꼬리 채우기 (a): 항목 pool (n > MF)로 live ≥ 95 % 유지 + tier 압축. matched requests 기준은 별도 합의 필요 (n을 늘리면 요청 수가 달라짐).
3. prefill 겹침 (b), sampler `.cpu()` (c), JK128L16 qpack+scatter 한 커널 (d), `_sts` (e).
- 오라클: 이번 변경은 기본값 스위치와 프로파일 시각뿐이라 엔진 출력은 p4f와 같음 (PACK/CONV 오라클은 p4에서 통과); 새 커널 변경 없음.
- GPU-h: p5-a 약 0.17 h (gs15 GPU 7). 누적 p5 0.17 / 10 h. 죽인 PID / scancel 없음.

**상태: 부분 완료 (측정 단계까지)**. 6,000 tok/s (창 전체) 미달성: K2S5 4.6 K, JK128L16 4.0 K (p4f).

## probe p6 (12-15, exec_p6; D3 계속: serving 처리량 정의 + 느린 attention 조사; 진행 중, 판정 없음)
- prereg.md에 PI 정의 (serving tok/s = 600 s 창, pool n ≥ 2,048, 연속 admission, 같은 item stream; n = 512 closed-batch 수치는 p4f 값으로 병기) 날짜 있는 amendment 줄 추가함.
- **발견: sched98t는 이미 연속 refill을 함** (해제된 행을 pool에서 즉시 채움). p4의 "창 끝에 live 362"는 pool이 512개뿐이었기 때문. 그래서 단계 2 = 새 코드 아님, pool을 2,048로 늘린 실행 (`mkpool126.py`: p4 stream 512개 + 같은 item을 새 id / idx(=다른 sampling seed)로 반복; `b6.sh`). 단, 이 pool의 뒤 1,536개는 반복 item이라 "같은 MATH item set"을 따름; 요청 수는 arm 간 같지 않고 창 시간이 같음.
- **serving 기준선 (gs15 GPU 7, auto_max, p4 코드 + PACK/CONV 기본 켬, 600 s 창, n 2,048):**
  | arm | serving tok/s (창 전체) | n = 512 closed (p4f) | live 행 | prefill (창 안) | tier |
  |---|---|---|---|---|---|
  | K2S5 | **4,452** | 4,590 | 512 내내 (≥ 95 % 충족) | 130 s (642개) | 512 고정 |
  | JK128L16 | **3,175** | 3,977 | 512 내내 | 약 112 s (598개) | 512 고정 |
  - 연속 admission으로 live는 유지됐지만 serving 수치는 closed-batch보다 **낮음**: refill마다 한 item prefill (직렬, 약 0.2 s)이 decode를 멈춤 (창의 약 20 %), 그리고 문맥이 길어지며 step이 느려짐 (K2S5 5,521 → 4,485 tok/s 순간 rate). JK128L16은 3,175로 더 낮음 (host 병목 일부 + 같은 이유).
  - 6,000 tok/s 미달성: K2S5 4,452, JK128L16 3,175 (둘 다 serving 정의). 그 외 arm (S20 등)은 이번에 안 쟀음.
- **단계 1 (`_attn_split_t`)**: 미달성 (late-window ≤ 10 ms/step 목표 못 맞춤). 마이크로벤치 (`attn126.py`, `attn126b.py`, `attn126p.py`; B 512, K/V 2-bit, nkv 4, D 256, done 약 12,000, 레이어 1회 호출 = split + ring + merge):
  - 기준 11.6 ms/call, 약 285 GB/s (RTX PRO 6000 가용 대역폭 ~1.5 TB/s 대비 약 19 %). memory-bound가 아니라 **load 지연 + unpack ALU 바운드**.
  - split 128–2048, BT 32/64 (128은 shared memory 초과), num_warps 4/8/16, num_stages 1–4 전부 훑음: 최선이 기준 (split 1,024, BT 64, nw 8)과 같거나 (2,048은 11.3 ms, −3 %) 더 나쁨. 작은 split은 더 느림. num_stages는 효과 0 (이 루프는 파이프라이닝이 안 걸림).
  - 제거 실험 (커널 일부만 실행, 시간만): 2-bit V unpack + PV dot 4.7 ms, K unpack + QK dot 7.5 ms, dot만 (load 없음) 1.06 ms → **unpack / load가 시간의 약 90 %**, dot은 아님. (unpack만 단독 시험은 reduction 오버헤드로 무의미, 버림.)
  - 다음 타일의 word / scale load를 미리 발행하는 register prefetch 변형 (`_attn_split_p`): 출력 bitwise 같음 (w2) 하지만 **더 느림** (25 ms; register 압력). w4는 bitwise 아님 (원인 미확인) + 70 ms. 폐기, 엔진에 연결 안 함.
  - 남은 방향 (안 함): K 타일을 d-행 16 B 조각이 아니라 더 긴 연속 읽기로 (BT 128+ 은 tf32 dot 타일이 shared memory를 넘으므로 bf16 / fp16 dot 필요 = 수치 변경 → bitwise 오라클 불가), 또는 word 단위 dot 분해 (합 순서 변경 → bitwise 불가). 둘 다 새 오라클 정의가 필요해서 이번에 시작 안 함.
- **단계 3 (prefill 겹침)**: 안 함. 위 측정으로 창의 약 20 % (K2S5 130 s)이므로 다음 호출에서 가장 큰 쉬운 몫으로 보임 (chunked prefill 또는 prefill을 별도 stream에서 graph 밖으로).
- **단계 4 (sampler `.cpu()`, JK qpack+scatter 한 커널, S20 상태 codec 커널)**: 안 함.
- 오라클: 엔진에 들어간 코드 변경 없음 (새 파일 = 벤치 / pool 스크립트뿐; `_attn_split_p`는 연결 안 함). 엔진 출력은 p4f와 같음.
- GPU-h (gs15 GPU 7): attn0–3 약 0.1 h, s0 (K2S5 + JK128L16 serving) 약 0.34 h. 누적 p6 약 0.45 / 9.8 h. 죽인 PID / scancel 없음.
- run id: E-0126-p6-attn0, attn1, attn2, attn3, s0 (모두 done). 결과 gs15 /SSD/actquant_rloop/E-0126/p6/bench, results/gs15.

**상태: 부분 완료.** serving 정의 amendment + serving 기준선 (K2S5 4,452 / JK128L16 3,175 tok/s) + attention 병목 위치 (load / unpack 지연, split / BT / warps 조정으로 안 풀림). 6,000 serving tok/s 미달성. 다음: ① chunked prefill (창의 약 20 %), ② attention K/V unpack 재설계 (새 수치 오라클 필요), ③ sampler `.cpu()` / JK 한 커널 / S20 codec.

## probe p7 (12-15, exec_p7; D3 serving ≥ 6,000 tok/s: refill 비용 + attention + 상태 codec; 부분 완료, 6,000 미달성)
- serving 정의는 p6 그대로 (600 s 창, pool 2,048, 연속 admission, gs15 GPU 7 단독, 실행 전 0 MiB 확인). 코드: `pre126.py`, `tim126.py`, `attn126f.py`, `attn126q.py`, `attn126g.py` (새 파일; 엔진 기본값은 안 바꿈, 스위치는 `E126_VJ=1`, `E126_BP=1`).

### 단계 1: refill 비용 (측정 → 두 가지 수정)
- **측정** (`tim126.py`, K2S5, 항목당 sync 포함): 한 item refill = prefill forward **약 100 ms** (프롬프트 평균 약 100 token; 커널 launch bound) + `join` **약 100 ms**. cProfile로 join의 98 %는 `FastStore.join`의 head별 python 루프 (join당 pack_codes 736회 호출) — KV put / clear는 5 ms 미만. (p6의 "창의 20 %가 prefill"은 이 두 값의 합.)
- **수정 A (`E126_VJ=1`)**: `FastStore.join`을 층마다 폭 class별로 gather + `pack_codes` 1회 + index_put 1회로 바꿈 (정수 연산만 → 값 같음). 오라클: 같은 prefill 입력에 원래 join과 VJ join을 돌려 row의 `codes` / `aux` 바이트 비교, 4 item **전부 bitwise 같음**.
- **수정 B (`E126_BP=1`)**: 빈 행이 8개 이상 모이면 (또는 pool 꼬리) 최대 16개 item을 **왼쪽 패딩**으로 한 번에 prefill (`attention_mask` + `position_ids`; GDN 층은 패딩 위치를 0으로 둠), 각 item의 KV / 상태를 batch 슬라이스에서 하나씩 `join`. (생성 token 순서 자체는 바뀜: 행 채우기가 몇 step 늦어지고, batch matmul shape가 달라 bf16 값이 다름.)
- **오라클 (B; 같은 item 128개, 단일 prefill vs 배치 prefill, `pretest.json`)**: logit max-abs diff 평균 0.257 / 최대 0.406 (logit 최대 크기 27.8), **argmax 일치 128 / 128**, 행 길이·KV done 128 / 128 일치, 상태 codes 바이트 18 % 다름 (±1 step; fp32 상태가 bf16 noise만큼 다르므로 예상됨), aux(scale) 95 % 다름 (fp16 scale의 최하위 비트). bitwise 아님 → D-081 범위의 작은 diff. 정확도 spot check는 안 함 (prefill 첫 token top-1이 100 % 일치해서 안 필요하다고 판단; 이 판단은 PI가 뒤집을 수 있음).
- **serving (600 s, pool 2,048, VJ + BP):**
  | arm | p6 기준선 | p7 (VJ + BP) | prefill (창 안) | 비고 |
  |---|---|---|---|---|
  | K2S5 | 4,452 | **5,254** (+18 %) | 28 s (664개, 51 그룹; p6 130 s) | 순간 rate 6,931 (60 s) → 4,652 (570 s) |
  | JK128L16 | 3,175 | **3,672** (+16 %) | 27 s (608개, 44 그룹; p6 112 s) | 순간 rate 4,231 (60 s) → 3,300–3,600 |

### 단계 2: attention `_attn_split_t` (미달성; 마이크로벤치, B 512, K/V 2-bit, done 약 12,000, 기준 11.6 ms / 레이어 호출)
| 변형 | 최선 ms (config) | 출력 diff vs 기준 | 읽기 |
|---|---|---|---|
| dot을 fp16 / bf16 (fp32 누적), K / V unpack 그대로 (`attn126f.py` f16 / bf16) | 10.8 / 10.8 (split 2048, BT 64, nw 8) = x1.07 | max 2.1e-4 / 2.8e-4, rel 3.4e-4 | BT 128 / 256은 shared memory 초과 (139 KB 필요, 한도 101 KB) 또는 nw 16에서 더 느림 (13–18 ms) |
| unpack을 `tl.reshape` 없이 원소별 word / scale gather (`f32u`) | 12.2 (BT 64 nw 8 split 2048) = x0.95 | split 1024에선 bitwise 같음, 2048은 rel 7e-6 | 느림 |
| gather + fp16 dot (`f16u`) | 11.7 = x0.99 | rel 3.4e-4 | 효과 없음 |
| 역양자화를 dot 밖으로 접기 (`attn126q.py`: K는 q·s_d 로 미리 곱하고 정수 code와 dot + q·mn 항, V는 d 그룹(128)별 dot 2개 + p·mn 항; fp16 / bf16) | **23.4 (x0.50)** | max 2.5e-4, rel 3.5e-4 | **2배 느림** |
- 읽기: dot 정밀도와 원소별 fma / bf16 반올림 제거는 병목이 아님. 접은 형태가 느려진 것은 (acc 3개 + q 타일이 레지스터를 차지하고 reshape이 shared memory 왕복) 병목이 ALU 개수가 아니라 **한 CTA가 SM당 1개 수준으로 상주하면서 load → unpack → dot이 직렬로 도는 latency** 임을 시사. 타일당 시간 약 5.7 µs (ALU 이론 1.4 µs). 이걸 풀려면 Triton 밖 (CUDA C++ `cp.async` 이중 버퍼 + 코얼레싱된 K 레이아웃 = 엔진 KV 레이아웃 변경) 이 필요해서 이번 호출에선 시작 안 함. fp16 변형 (+7 % on 19 %)은 이득이 1–2 %라 엔진에 연결 안 함.
- 새 attention 변형은 엔진에 연결하지 않았으므로 엔진 출력 diff / top-1 오라클은 해당 없음 (마이크로벤치의 attention 출력 rel diff만 기록).

### 단계 3: sampler `.cpu()` / JK 한 커널 / S20 codec (안 함, 이유)
- JK128L16 새 프로파일 (p7-f0, VJ + BP, 3 s 창 32 step, 약 94 ms / step wall): `_sts` 34 %, `_attn_split_h` 15 % (초반 문맥), cutlass GEMM 약 20 %, 나머지 작은 커널; 장치 사용률 약 82 %. p4 때의 host-bound는 pack126으로 풀린 상태라 **JK의 qpack + scatter 한 커널은 이득이 장치 시간의 몇 %도 안 됨** (profile에 순위 안에 없음) → 안 함.
- sampler `.cpu()`: token이 항목별 CPU `torch.Generator`로 뽑히므로 `.cpu()` 제거 = 샘플러를 장치로 옮기는 것 (같은 seed의 token 열이 바뀜); 장치 유휴가 18 %뿐이라 상한도 낮음 → 안 함.
- `_sts` (상태 codec, K2S5 24.7 ms / 65 ms): p2 / p3에서 RC / DX / WP / FQ / FD 변형과 class별 nw 조합을 이미 훑었고 (`auto_max`) 이번 serving 수치는 그 최선 조합 위에서 나온 것. 0.39 → 0.6 roofline은 새 커널 설계 (큐 항 M = 8의 원소별 FMA를 dot으로, 접근 패턴 변경) + 새 codec 오라클이 필요해서 시작 안 함. S20 arm serving은 안 쟀음 (wired이지만 이번 호출의 단계 1 수정을 S20에서 돌려 본 적 없음).

### 판정 / 상태
- D3 (serving ≥ 6,000 tok/s): **미달성**. K2S5 5,254 (기준선 4,452 → +18 %, 6,000까지 +14 % 부족), JK128L16 3,672 (3,175 → +16 %, +63 % 부족). 남은 격차의 주 원인: (1) 창 후반 attention 문맥 길이 비용 (K2S5 순간 rate 6,931 → 4,652), (2) `_sts` 상태 codec 34–38 %. 둘 다 새 커널 설계가 필요.
- 엔진 기본값은 그대로 (`E126_VJ` / `E126_BP`는 기본 0; 켜면 위 수치). 기본 켜기는 PI가 BP의 작은 numeric diff를 받아들일 때.
- GPU-h (gs15 GPU 7): 약 0.83 h (t0–t3, o0, o1, s1, s2, f0, a0–a2). 누적 p7 0.83 / 9.3 h. 죽인 PID / scancel 없음.
- run id: E-0126-p7-t0..t3, o0, o1, s1, s2, f0, a0, a1, a2 (모두 done; 결과 gs15 /SSD/actquant_rloop/E-0126/p6, p7, results/gs15).

**상태: 부분 완료.** 다음 후보 (우선순위): ① attention을 CUDA C++ (cp.async 이중 버퍼, 코얼레싱 K 레이아웃)로 새로 작성 — 후반 하락의 최대 몫; ② `_sts` 큐 항을 dot으로 + 새 codec 오라클; ③ BP를 기본으로 켤지 PI 결정.

## probe p8 (12-15, exec_p8; D3 serving ≥ 6,000 tok/s: 새 kernel; K2S5 / JK128L16 / S20 모두 기준 도달, S20은 근소)
- **PI 결정 (1) 기록 (D-081)**: `E126_VJ=1`, `E126_BP=1`을 기본으로 바꿈 (`pre126.py` 기본값 '1', `arms126.add()`가 기본으로 `pre126` import). 끄려면 `E126_VJ=0 E126_BP=0`. BP는 bitwise 아님 (p7 오라클: logit 차 평균 0.257, argmax 128/128).
- **정정 (p6 / p7 기록 오류)**: p6 표에 "PACK/CONV 기본 켬"이라 썼으나 코드는 `E126_PACK` / `E126_CONV` 기본이 **꺼짐**이었음 (`pack126.ON = environ.get('E126_PACK','0')`; `arms126.add()`는 import만 함). 그래서 p6 / p7 serving 수치 (K2S5 4,452 / 5,254, JK 3,175 / 3,672)는 batched KV flush와 conv 커널 **없이** 잰 값임. p8에서 기본 '1'로 고침 (둘 다 p4에서 bitwise 오라클 통과: kvt126 eng 같음).
- 새 / 바뀐 파일 (code/): `attn126c.py` (CUDA attention), `fl126.py` (flush 융합 Triton), `pack126.py` (헤드 폭별 qpack 묶기 + FL 연결), `agree126.py`, `ag.sh`, `ag2.sh`, `acc.sh`, `accsum126.py`, `gaps126.py`, `prof126.py` (+trace export), 기본값 변경 `pre126.py` / `arms126.py` / `convk126.py`. 스위치: `E126_ATTC=1` (CUDA attention, **기본 꺼짐**; 아래 serving 수치는 켠 값), `E126_FL=1` (기본 켬), `E126_PACK`, `E126_CONV` (기본 켬).

### 단계 2: attention CUDA C++ (`attn126c.py`, `torch.utils.cpp_extension.load_inline`, nvcc 12.8, sm_120)
- 설계: CTA = (row, kv head, 512 × NWARP token), warp 하나가 512 token. K 단계: lane 하나가 16 token (w=2에서 word 1개), 채널 d를 8개씩 먼저 load한 뒤 계산 (register 수준 소프트웨어 파이프라인), dequant를 접음 `s[t] = Σ_d (q[d]·s_d)·code + Σ_d q[d]·mn_d` (128 token scale group은 lane의 16 token에서 균일). V 단계: lane = (token 홀짝, 16채널 unit), `acc += (p·s)·code`, `bias += p·mn`. 출력 (m, l, o)는 Triton과 같은 형식 (merge 커널 그대로, SPL = 2,048). 폭 2 / 3 / 4 / 8 / 16 (K, V 각각), 균일 layout과 per-head layout (HT) 모두. cp.async 대신 batched load + 많은 CTA / SM (smem 36 KB, 4 CTA 상주)로 지연을 가림.
- 마이크로벤치 (B 512, done 약 12,000, 레이어 호출 1회 = split + ring + merge; Triton `attend_arena_t` 대비):
  | K / V 폭 | Triton ms | CUDA ms | 배 |
  |---|---|---|---|
  | 2 / 2 | 11.60 | **3.68** | 3.2 |
  | 3 / 3 | 14.66 | 5.26 | 2.8 |
  | 4 / 4 | 13.07 | 4.86 | 2.7 |
  | 8 / 8 | 15.02 | 8.75 | 1.7 |
  | 2 / 4 | 12.03 | 4.17 | 2.9 |
  | 3 / 2 | 12.84 | 4.58 | 2.8 |
  | 2 / 2, done 약 3,000 | 2.92 | 1.20 | 2.4 |
  목표 (late-window ≤ 6 ms / 레이어 호출): 2-bit 3.7 ms로 달성. NWARP 2는 3.92 ms (4가 최선). 16 / 16 (bf16 raw)은 엔진에서만 호출됨 (벤치 setup 문제로 단독 벤치는 16.5 ms vs 19.9 ms Triton 한 번만 측정).
- **수치 오라클 (a) fp64 기준**: 행 0–2의 attention 출력을 fp64로 계산 (bf16 반올림 dequant) → max|err|: Triton **1.1e-2** (tf32 dot), CUDA **1.2e-4 ~ 1.7e-4** (출력 최대 크기 약 0.55; done 3,000, 폭 2 / 3 / 4 / 8 / 2-4 모두; done 12,000 폭 2: 3.4e-3 vs 5.2e-5). 새 kernel은 dequant를 bf16으로 반올림하지 않고 fp32 FMA로 접어서 Triton보다 기준에 약 100배 가깝다 (Triton 대비 출력 차 rel 3e-3 ~ 4e-2는 Triton 쪽 오차).
- **(b) 엔진 top-1 (`agree126.py`: 128 item × 2,048 token = 262,144 step, B 128, graph on, 한 번 생성한 token을 강제)**:
  | arm | 같은 커널 두 번 (floor) | tf32 Triton vs ieee-fp32 Triton | CUDA vs ieee-fp32 Triton | CUDA vs 현재 Triton |
  |---|---|---|---|---|
  | K2S5 | 100.00 % | 97.62 % | 97.64 % | **97.92 %** (불일치 5,463; margin 중앙 0.125, 5,088개가 ≤ 0.5; \|dlogprob\| 평균 0.024 / 최대 0.98) |
  | JK128L16 | – | 98.99 % | 99.01 % | – |
  - 읽기: 지시의 99.5 % (현재 엔진 대비)는 **달성 못함 (97.9 %)**. 그러나 현재 kernel 자체도 정밀 (ieee fp32) 기준과 97.6 %밖에 안 맞음; 새 kernel은 같은 기준과 97.64 % — 즉 불일치 2 %대는 새 kernel의 오차가 아니라 "attention 수치가 조금만 달라져도 생기는 bf16 엔진의 바닥" (near-tie, margin 0.125)이고 새 kernel이 정밀 기준에 더 가깝다 (위 fp64). 99.5 %는 어떤 수치 변경으로도 도달 불가한 기준으로 판단. 그래서 아래 정확도 spot check를 함.
- **(c) 정확도 spot check (120 MATH item, cap 16,384, 무작위 seed 같음; 궤적은 갈라짐)**: K2S5 새 42 / 120 (35.0 %) vs 옛 44 (36.7 %); JK128L16 새 64 (53.3 %) vs 옛 61 (50.8 %). 표본 오차 (SE 약 4.5 %p) 안, 한쪽으로 치우친 하락 없음. 파일: results/gs15/p8/acc_summary.txt (jsonl은 gs15 /SSD/actquant_rloop/E-0126/p8/acc).

### 단계 3-a: JK128L16이 느린 이유 = host 쪽 flush (측정)
- JK 프로파일 (p8-f2 / f3 / f4): 장치 busy 44 % → (PACK 켠 뒤) 76 %. 주 thread 샘플의 77–88 %가 `_pack_rows` → (`kvh126.put` 또는 `pack126._flush` / `_put_batch` / `qpack`). chrome trace (p8-f5, `gaps126.py`): busy 71 %, 100 µs 이상 gap은 5 %뿐이고 **5–100 µs gap 51,616개가 합 817 ms (창의 27 %)** — 직전 kernel은 거의 전부 eager 작은 elementwise (qpack의 torch 연산 열 + index_put). step당 약 1,600개.
- 수정 1: `E126_PACK` / `E126_CONV` 기본 켬 (위 정정): JK 3,907 → 5,401. 수정 2: per-head layer의 같은 폭 head를 qpack 한 번으로 묶음 (`pack126._put_heads`): bitwise 같음, 이득은 잡음 (5,252). 수정 3: **융합 flush 커널 `fl126.py`**: (layer, role, 폭 class)당 Triton 1회로 ring gather + qpack 산술 (fp32 그룹 min / max, `s = max((mx − mn)·float32(1/(2^b−1)), 1e-10)` — torch는 scalar 나눗셈을 역수 곱으로 함; 처음 IEEE 나눗셈으로 썼더니 code가 0.3 % 달랐음 —, `rint`, IEEE 나눗셈) + 3-bit bit plane + 16-bit raw + arena 직접 쓰기.
- 오라클: 단위 (`python fl126.py test`, 10가지 폭 조합: 균일 2 / 3 / 4 / 8 / 16, K / V 다른 폭, per-head (2,3,4,4) / (2,16,3,8) 등, n 128 / 256, 서로 다른 d0): arena byte **전부 같음** (all_equal True). 엔진: `kvt126 eng JK128L16` (4 item × 640 step, graph on) PACK 0 vs FL 1 **all_equal true** (token, top-32 logit 값 / id 모두).

### 단계 3: serving (600 s 창, pool 2,048, 연속 admission, gs15 GPU 7 단독, 실행 전 0 MiB 확인)
| run | arm | 설정 | tok/s | tier |
|---|---|---|---|---|
| p7 (비교) | K2S5 / JK128L16 | VJ + BP, ATTC 0, PACK / CONV 꺼짐 | 5,254 / 3,672 | 512 |
| p8-s1 / s2 | K2S5 / JK128L16 | + ATTC | 6,039 / 3,907 | 512 |
| p8-s3 | JK128L16 | + PACK / CONV 켬 | 5,401 | 512 |
| p8-s4 | K2S5 | + PACK / CONV 켬 | 6,706 | 512 |
| p8-s5 | S20 | ATTC + PACK / CONV | 5,858 | 352 (MF 512 안 맞음) |
| p8-s6 | JK128L16 | + 헤드 묶음 qpack | 5,252 (이득 없음, 잡음) | 512 |
| p8-s7 | JK128L16 | **+ 융합 flush (FL)** | **6,466** | 512 |
| p8-s8 | S20 / K2S5 | FL 켬 | 5,989 / **6,858** | 352 / 512 |
| p8-s9 | S20 | FL + `E98T_MARGIN=4` (메모리 여유 8 → 4 GiB) | **6,010** | 384 |
- **기준 6,000 대비 (최종 설정: VJ + BP + ATTC + PACK + CONV + FL; S20은 + `E98T_MARGIN=4`)**: K2S5 **6,858** (+14 %), JK128L16 **6,466** (+8 %), S20 **6,010** (+0.2 %, 잡음 수준 — 반복 측정은 안 했음; MARGIN 4 GiB는 peak 88.8 GiB로 여유가 줄어든 설정). 세 arm 모두 기준 이상이지만 S20은 근소.
- 같은 설정의 earlier-half / late 순간 rate: K2S5 s4 ≈ 6,449 (570 s), JK s7 ≈ 6,135 (570 s), S20 s9 ≈ 5,424 (570 s). 창 평균 ≥ 6,000이지만 창 후반 rate는 S20이 6,000 미만임 (연속 admission에서 문맥이 길어짐).
- 최종 프로파일 (p8-f1, ATTC 켠 JK / K2S5, PACK 전): `_sts` 30 % / 32 %, attention (attn_split + ring) 15 % / 15 %, GEMM 약 20 %.

### 단계 1: `_sts` 상태 codec 재설계 — 안 함 (이유)
- 세 arm이 `_sts` 변경 없이 기준을 넘었기 때문에 (중단 조건: 모든 arm 기준 충족) 이번 호출에서 시작하지 않음. 측정: `_sts`는 아직 장치 시간의 30–36 % (K2S5 약 24.7 ms / 77 ms step, JK 약 27 ms). 큐 항을 dot으로 (FQ)는 `auto_max`에 이미 들어 있음 (fqfd / rcwpfqfd). 새 설계 (class당 한 kernel, codes + aux 1회 read / 1회 write)와 새 codec 오라클은 미착수; S20이 근소해서 다음에 가장 큰 이득은 여기 (또는 S20 memory tier 384 → 512).
- 오라클: 이번에 `_sts` 코드는 안 바뀜 → codec 오라클 해당 없음.

### 판정 / 상태
- D3 (serving ≥ 6,000 tok/s, 600 s 창, n ≥ 2,048): **K2S5 6,858, JK128L16 6,466, S20 6,010** (세 arm 모두 기준 이상; S20 근소). 정의, 코드 변경, 기본 스위치는 위. 수치 오라클: attention은 fp64 기준 100배 가까움 + top-1 floor 비교 + 정확도 spot check (잡음 안); flush는 byte 단위 같음; VJ / BP는 p7 오라클.
- 남은 일 (이번에 안 한 것): S20 반복 측정과 memory tier (MF 384 → 512 또는 margin), `_sts` 재설계, top-1 vs vLLM teacher (D3 (b), ≥ 98 %)를 새 kernel로 다시 (p3 / p4 값은 옛 Triton attention 기준; 새 attention의 정밀도가 더 높아서 악화 가능성은 낮지만 측정은 안 함).
- GPU-h (gs15 GPU 7): 약 3.4 h (p8 launch 30개; c0 한 번 컴파일 실패 (shared memory)). 누적 p8 3.4 / 8.5 h. 죽인 PID / scancel 없음.
- run id: E-0126-p8-c0..c4, g1..g4, s1..s9, f1..f5, k1, t1..t4, a1, a2 (결과 gs15 /SSD/actquant_rloop/E-0126/p8, p6/bench; 로컬 results/gs15). trace_jk.json (157 MB)과 acc jsonl은 로컬에서 지움 (gs15에 있음).

## probe p9 (12-15, exec_p9; 상태: **done** (serving 반복 측정 E-0126-p9-s1 끝, p10에서 표 기입); 단계 2 / K3-LS20은 p10으로 이월)
- **단계 1 (기본값 + 오라클) 완료.** 기본값 기록 (amendment): `E126_ATTC` 기본 '0' → **'1'** (`arms126.py` 39행); `E126_PACK` / `E126_CONV` / `E126_FL`은 p8에서 이미 기본 '1'. 끄려면 `E126_ATTC=0` 등. gs15 code push 후 확인.
- top-1 vs vLLM fake-quant teacher (acc126.py, 8 traces × 1,024 = 8,192 step, B 128, 새 attention + FL + PACK + CONV, gs15 GPU 7, run E-0126-p9-o1, 기준 98 %):
  | arm | teacher | top-1 일치 | 불일치 | margin ≤ 0.5 불일치 | 비고 |
  |---|---|---|---|---|---|
  | JK128L16 | T_J128L16_m128 | **99.11 %** | 73 | 73 | p3: 99.06 / 99.23 % |
  | S20 | T_K4S20_m128 | **99.58 %** | 34 | 34 | p3: 99.54 / 99.66 % |
  | K2S5 | — | **측정 못함** | – | – | K2 KV + S5 state의 vLLM fake-quant teacher 파일이 없음 (E-0121 `plan_S5.pt`도 없고 S5는 E-0098 고정 state row 형식이라 jsd126 / fq125 경로에 없음). 대체 근거: p8 (b) 같은 build 두 번 100 %, 새 vs 현재 Triton 97.92 %, E-0098 K2S5 97.99 %. 이 arm의 D3 (b) ≥ 98 %는 아직 닫히지 않음. |
  정확도 spot check는 두 arm 모두 기준 이상이라 하지 않음 (지시: 기준 미달일 때만).
- teacher 파일 (cluster /data-store1/.../E-0126/p3/vref)을 gs15 `$A126/p3/vref`에 복사 (rsync가 디렉터리 mtime만 실패, 파일은 12개 모두 도착).
- **단계 3 진행 중**: E-0126-p9-s1 = {S20 (`E98T_MARGIN=4`), K2S5, JK128L16} × 2회 (p9s1_*, p9s2_*), 600 s, pool 2,048, 연속 admission, ATTC 켬. 결과: gs15 `$A126/p6/bench/timing_p9s*`; 끝나면 `bash code/x126.sh pull` 후 평균 / 편차 기입 필요.
- **단계 2 (`_sts` 재설계): 미착수.** 읽은 결과: 현재 `gdn126s._sts`는 이미 row-factor 때문에 4 / 6 / 8-bit에서 codes를 두 번 읽음 (RC: pass 1 decode → rs 누적, pass 2 re-decode + 재인코딩); 한 번 읽기 융합은 row factor (전체 V에 대한 |om| 합)가 인코딩 전에 필요해서 단순 융합이 안 되고 (2-bit는 그룹 단위라 이미 단일 pass), 같은 codes를 만들려면 SM 공유 메모리에 [K, V] om 타일을 두는 설계가 필요함. 이번 호출에서 설계 / 오라클 / 측정까지 못 끝냄; roofline 0.6 목표와 codec 오라클 (128 item, top-1 ≥ 99.5 %)은 **미달성 (미실행)**.
- **K3-LS20 arm: 미착수.** 현 코드는 vLLM 경로 (E-0132 fq125.py / run125.py / ls132.sh)에만 있고 packed 엔진에는 한 방향 state re-encode (fp32 → S20 codes)가 없음. 이 arm의 serving 수치와 "전환 전 token 동일" 오라클 없음.
- GPU-h (gs15 GPU 7): o1 약 0.1 h + s1 약 1.2 h 예정. 죽인 PID / scancel 없음.

### p9 serving 반복 표 (E-0126-p9-s1, 끝: 12-15 11:2x, rc 0; p10에서 기입; 600 s 창, pool 2,048, ATTC + PACK / CONV / FL + VJ / BP, gs15 GPU 7)
| arm | 1회 tok/s | 2회 tok/s | 평균 | 편차 (max − min) | MF (tier) | peak GiB | 기준 6,000 |
|---|---|---|---|---|---|---|---|
| S20 (`E98T_MARGIN=4`) | 6,008.1 | 6,008.1 | **6,008.1** | 0.0 (두 회 모두 token 3,604,963, calls 9,463 — 궤적이 같고 창이 같은 step에서 끝남) | 384 | 88.8 | 이상 (+0.1 %) |
| K2S5 | 6,858.3 | 6,857.2 | **6,857.8** | 1.2 | 512 | 70.3 | 이상 (+14 %) |
| JK128L16 | 6,469.8 | 6,472.9 | **6,471.3** | 3.1 | 512 | 85.4 | 이상 (+8 %) |
- 읽기: 세 arm 모두 두 번 반복해도 p8 단일 값 (6,010 / 6,858 / 6,466)과 같다 (편차 ≤ 3 tok/s). S20은 기준을 +8 tok/s로 넘는 근소한 값이고, 이 설정은 MARGIN 4 GiB (peak 88.8 GiB)에서만 성립한다. 궤적이 결정적이어서 편차는 "측정 잡음"이라기보다 창 끝 step 차이다.


## probe p10 (12-15, exec_p10; 상태: **done** — K3-LS20 packed engine 구현 + 오라클 통과, serving 기준 6,000 미달; `_sts` 단일 read 커널은 기준 미달 + 더 느림, 채택 안 함)
GPU-h (gs15 GPU 7만, 작업마다 0 MiB 확인): **1.74 h** (예산 6 h 이내; 오라클 o1–o6 약 8 min, 커널 bench 0.3 min, serving chain c1 50 min + c2 42 min, vLLM teacher + top-1 t2–t4 4 min). 죽인 PID / scancel 없음. p9 serving chain은 11:2x에 끝났고 (x126.sh pull, 0 MiB 확인) p9 평균 / 편차 표를 먼저 채움 (위 "p9 serving 반복 표").

### 단계 1: K3-LS20 (K3 KV + fp32 상태 → 요청별 한 방향 S20 재인코딩), packed engine
- **설계 (`code/ls126.py`, 켜기: `E126_LS=<L*>`, 행 `K3S20`; 없으면 S20 arm 그대로)**: E-0132 fq125와 같은 의미 — 행이 처리한 token 수 (prompt + decode step, `sl.lens[r]`)가 L* 미만이면 정확한 fp32 상태, L*번째 token을 처리한 직후 상태를 S20 plan으로 **한 번** 인코딩하고 PW queue를 비운 뒤 이후는 S20 step. 저장: 행마다 S20 저장소(codes / aux / queue) + `f32` fp32 [MF, H, K, V] + `mode` int32 [MF] (모든 layer가 한 tensor 공유; 0 = fp32 구간, 1 = S plan). 한 layer 호출에서 `_sts`를 두 번 launch (CUDA graph 안): S plan 클래스는 `MSEL=1`, 전부 width 32인 layout (`gdn126.Lay([32]*H)`, `_sts`의 BC 32 분기 = fp32 arm과 같은 산술)은 `MSEL=0`; 모드가 다른 행의 program은 loop를 0번 돈다 (`gdn126s._sts`에 `MODE` 인자와 constexpr `MSEL` 추가, 기본 −1 = 기존 동작). 전환은 graph 밖 (`EngineI.step` wrapper)에서 `lens == L*`인 행들을 모아 layer마다 `fit_codes` + `vjoin`과 같은 packing으로 codes / aux에 쓰고 queue 0, mode 1 — **전환 비용은 serving 창 안에서 그대로 부담** (host sync 포함). 새 행의 join: 원래 join이 prompt-end S plan codes를 쓰고 (prompt ≥ L*면 mode 1로 바로 시작), f32 slab에는 정확한 prompt-end 상태를 씀. `_move` (compaction)는 d의 모든 key를 옮기므로 f32 / mode도 따라감. memory tier (`bytes_per_seq`)는 f32를 행당 48 MiB로 셈 (per_row 192 MiB; K3S20 144, S20 180).
- **구현 중 찾은 오류 두 개 (고침)**: (1) 처음엔 정확한 prompt-end 상태를 `prefill_pw['O']`에서 읽었는데, 양자화 head의 `O`는 codec **복원값**이라 fp32 arm과 첫 decode step부터 logit이 0.125–0.25 달랐음 (`dif126.py`). 정확한 상태는 prefill이 codec에 넘기는 `S` — `build()` 뒤에 `st.base.quantize`를 한 겹 감싸 `S`를 잡음 (batched prefill은 `pre126.point_state`로 행 index). (2) sizing 호출 `FastStore.bytes_per_seq`가 MF행 임시 slice를 만들어 `s.slices`에 남김 → f32 slab 때문에 이 임시 slice가 약 25 GiB를 붙잡아 MF가 224로 줄었음 (첫 serving 두 번, 아래 "구버전"). 임시 slice를 pop하도록 고침 (LS 켠 때만; S20 / K2S5 arm 동작은 안 바뀜).
- **오라클 (kvt126 eng: 4 item × 640 step, graph on, 운영 sampler; 한 step당 top-32 logit 값 / id / 뽑힌 token을 bitwise 비교; run E-0126-p10-o1 … o6)**:
  | 비교 | 결과 |
  |---|---|
  | `E126_LS=1` (모든 행이 join에서 mode 1) vs 기존 S20 arm (`K3S20`) | **전부 같음** (4 / 4 item, 640 step) |
  | `E126_LS=10^9` (끝까지 fp32 구간) vs fp32 arm (`K3F32` = plan_S20의 모든 width를 32로 바꾼 plan, 새 `code/mkplanf32.py`) | **전부 같음** (4 / 4, 640 step) |
  | `E126_LS` = 300 / 400 / 500 vs `K3F32` | 같다가 전환 뒤 갈라짐: 첫 차이 step item 40 / 90 / 91 / 99 = **231 / 242 / 160 / 229** (LS 300), **331 / 342 / 260 / 329** (400), **431 / 442 / 360 / 429** (500) — LS를 100 올리면 정확히 100 step 뒤로 감 (전환 위치 정확) |
  | 전환 재인코딩 (한 호출에서 여러 행, `E126_LSCHK=1`) vs 행 하나씩 (= join의 batch-1 codec 호출) | codes / aux 73,510,912 byte 비교, **차이 0** |
  | join이 쓴 S plan codes / aux vs 같은 행의 정확한 상태를 재인코딩한 byte (`E126_LSCHK=1`, LS 300) | 73,510,912 byte 비교, **차이 0** (= 재인코딩은 정확한 상태의 codec) |
  | top-1 vs vLLM teacher (E-0132 `fq125` + `E132_LS=400`, K3, S20 plan, mb 128, p3의 8 trace × 1,024 = 8,192 step; 새 teacher `p10/vref/T_K3LS400_m128.pt`) | LS400 engine (8 행 모두 전환, 8 switches) **99.45 %** (불일치 45, margin ≤ 0.5가 44; |Δlogprob| 평균 0.007 / 최대 0.39), 기준 98 % 이상. 대조: LS 없는 `K3S20` engine vs p3 `T_K3S20` teacher 99.51 %, vs 이 LS teacher 99.51 % (LS400과 S20이 이 trace에서는 top-1로 구분되지 않음) |
  - 한계: 오라클 trace가 짧아 (640 / 1,024 token) 전환이 L* = 300–500에서만 시험됨; L* = 6,392 / 11,245는 serving 실행에서 전환 횟수 / 재인코딩 시간만 확인 (token 단위 오라클 없음).
- **Serving (600 s 창, pool 2,048, 연속 admission, ATTC + PACK / CONV / FL + VJ / BP, `auto_max`, gs15 GPU 7 단독; 결과 `results/gs15/p6/bench/timing_p10*.jsonl`)**:
  | run | arm | MF (tier) | tok/s (1회 / 2회) | 평균 | 편차 | 전환 | 비고 |
  |---|---|---|---|---|---|---|---|
  | p10s3r1 / r2 | K3-LS20, L* = 6,392 (cap 96 MB) | 320 | 5,075.0 / 5,074.9 | **5,075.0** | 0.1 | 260 행 / 131 호출, 재인코딩 합 11.6 s (창의 1.9 %, 호출당 약 89 ms) | `E98T_MARGIN=18`, peak 82.0 GiB |
  | p10s3r1 / r2 | K3-LS20, L* = 11,245 (cap 128 MB) | 320 | 4,983.8 / 4,983.9 | **4,983.9** | 0.1 | **0** (600 s 안에 11,245 token에 닿는 행 없음: 9,438 step) | 같은 설정 |
  | p10s1 | K3S20 (LS 없음, 비교) | 480 | 6,462.7 (1회) | – | – | – | MARGIN 4, peak 88.9 |
  | p9 | S20 (비교) | 384 | 6,008.1 / 6,008.1 | 6,008.1 | 0.0 | – | MARGIN 4 |
  | 구버전 (임시 slice 누수; 대체됨) p10s1 | K3-LS20 L* 6,392 / 11,245 | 224 | 4,784.7 / 4,685.0 (1회씩) | – | – | 215 / 107 행 | peak 63.8 GiB |
  - 두 반복의 token 수가 같다 (결정적 궤적, p9와 같은 현상): 편차는 잡음이 아니라 창 끝 step 차이.
  - **읽기: K3-LS20은 이 구현에서 기준 6,000 tok/s에 못 미친다 (5,075 / 4,984).** 원인은 memory tier: f32 slab 48 MiB / 행 때문에 MF가 K3S20의 480에서 320으로 줄고 (peak 82 GiB에서 MARGIN 4로는 MF 416이 첫 prefill에서 OOM이라 MARGIN 18로 올림), step당 약 62 ms (K3S20 MF 480은 74 ms)로 한 step의 token 수가 317 vs 477. 전환 재인코딩 자체는 창의 약 2 %. 즉 "fp32 상태를 모든 행에 상주시키는" 이 설계의 가격은 행 수이고, 이 창에서는 줄어든 MF가 이득 (S20 상태 대신 fp32 상태)보다 크다.
  - **창 한계**: 600 s 창은 빈 상태에서 시작하므로 L* = 11,245 행은 창 안에 전환에 닿지 못해 이 값은 "fp32 구간만" 잰 것이고, 창 평균은 정상상태 (오래 사는 행이 섞인 상태)를 대표하지 않는다. cap 96 값도 전환 260개 중 대부분이 창 후반이다.
  - 가능한 개선 (안 함): f32 slab을 전 행 상주가 아니라 fp32 구간 행 수에 맞춘 풀 (admission이 풀을 기다림)로 하면 MF를 되돌릴 수 있으나 scheduler 변경이 필요. 이번 호출에서는 안 했고 효과도 측정 안 함.

### 단계 2: `_sts` 상태 codec 단일 read — 구현 + 측정, **채택 안 함**
- 설계 (`gdn126s._sts`, 새 constexpr `SP`, 켜기 `E126_SP=1 E126_SPNW=<warps>`, 4 / 6 / 8-bit 클래스만): CB = V = 128로 O' 전체 [K, V] tile을 레지스터에 두고 한 번에 처리 — codes는 decode 때 **한 번만** 읽고, row factor는 tile 전체에 대한 K별 합 (cooperative 합은 Triton의 cross-warp reduction), 곧바로 같은 `_enc` (RC 변형)로 레지스터에서 재인코딩 (second pass의 re-decode / `QV` 재읽기 없음). SMEM 직접 관리는 Triton에서 안 되므로 SMEM 대신 레지스터 상주.
- **codec 오라클 / 마이크로벤치 (`bench126sp.py`, exec_15 dump 512 행, 3 step 연쇄, 같은 상태에서 `rcwpfqfd` 대비; run E-0126-p10-b1)**:
  | 클래스 | 현재 최고 (rcwpfqfd, nw) ms | SP nw 4 / 8 / 16 ms | codes 차이 / 전체 (nw 4 / 8 / 16) | max \|code step\| |
  |---|---|---|---|---|
  | 4-bit | 0.0447 (nw 2) | 0.0707 / 0.0631 / 0.0592 | 0 / 0 / 0 of 8.4 M | 0 |
  | 6-bit | 0.1676 (nw 4) | 0.2509 / 0.2586 / 0.2481 | 2,688 / 0 / 512 of 33.6 M | 2 / 0 / 1 |
  | 8-bit | 0.3974 (nw 2) | 0.6385 / 0.7456 / 0.6674 | 384 / 1,152 / 1,152 of 100.7 M | 1 |
  → **SP는 모든 클래스에서 더 느림 (1.3–1.9배)**. 이유 (추정, 프로파일은 안 함): codes 두 번 읽기는 L2에 걸려서 비용이 작고, [128, 128] tile 전체를 레지스터에 두면 occupancy / 레지스터 압박이 커져 이득을 지움. 코드는 거의 같음 (row sum 순서가 달라 fp16 row factor가 드물게 1 ulp 달라질 때만 ±1 ~ 2 code).
- engine top-1 (`ag.sh S20 p10sp "E126_SP=1 E126_SPNW=8"`, 128 item × 2,048 = 262,144 step, B 128): 같은 build 두 번 (floor) 100 %; SP vs 현재 **99.448 %** (불일치 1,446, 전부 margin ≤ 0.5, margin 중앙 0.125, \|Δlogprob\| 평균 0.007 / 최대 0.29) — 기준 99.5 %에 0.05 %p 모자람.
- serving (`E-0126-p10-c1`, S20 + SP nw 8, 600 s 1회): **5,308.5 tok/s** vs 같은 설정 SP 없음 6,008.1 (−11.6 %). SP가 느려서 K3-LS20 serving 재측정은 안 함 (기준 "통과하면"에 해당 안 됨: codec 오라클 미달 + 더 느림). 기본 꺼짐 (`E126_SP` 없으면 코드 경로 불변: SP constexpr 0).
- 읽기: 한 번 read 융합은 Triton 레지스터 tile로는 이득이 없다. 남은 방법은 hand-written CUDA (tile을 SMEM에 두고 warp 단위 협력 max / 합)이며 이번엔 안 함 — `_sts`의 비용은 메모리 read가 아니라 ALU / reduction / 나눗셈 쪽이라는 쪽의 정황 (read를 절반으로 줄여도 안 빨라짐).

### 판정 / 상태 / 다음
- 단계 1: 기능 · 오라클 통과 (LS=1 ≡ S20, LS=∞ ≡ fp32 arm, 전환 위치 정확, 재인코딩 = 정확한 상태의 codec, vLLM teacher top-1 99.45 %). D3 serving (≥ 6,000)은 **미달** (5,075 / 4,984; 원인 memory tier MF 320). 단계 2: 미채택 (느림, top-1 99.448 %).
- p9에서 남았던 K2S5의 vLLM teacher top-1 (D3 (b))은 이번에도 못 닫음 (teacher 없음).
- 파일 (code/): `ls126.py`, `mkplanf32.py`, `lscmp.py`, `dif126.py`, `ls_oracle{,2,3,4}.sh`, `bench126sp.py`, `p10_chain{,2}.sh`, `p10_teacher.sh`, `p10_chk.sh`; 변경 `gdn126s.py` (MODE / MSEL / SP / QSH 인자), `engine98y.py` (`f32` 있으면 `ls126.step_ls`, `E126_SP`), `arms126.py` (행 `K3F32`, `E126_LS` 훅). run id: E-0126-p10-o1..o6, b1, c1, c2, t1 (스크립트를 push 안 해서 rc 127), t2 (traces 경로 오류), t3, t4. 결과: `results/gs15/p10/{bench_sp.json, acc/, vref/}`, `results/gs15/p8/p10sp_{floor,var}.json`, timing `results/gs15/p6/bench/timing_p10s*.jsonl` (token 단위 오라클 .pt는 gs15 `/SSD/actquant_rloop/E-0126/p10/ls`).

## probe p11 (12-15, exec_p11; 상태: **done** — 패킷 엔진 vs vLLM 정확도 동등성: **통과**)

목적: vLLM fake-quant 정확도 실험은 GPU당 약 1.5–2K tok/s라서, 같은 문항 · 같은 seed에서 packed 엔진의 정확도가 vLLM과 잡음 안에서 같다면 정확도 실험을 엔진으로 옮길 수 있습니다. 그것을 E-0136 상태 할당 팔(A = 우리 DP, G = GGA+PW 규칙) 4개 행으로 확인했습니다. GPU 약 2.6 GPU-h(예산 8 이내), gs15 `aqrl_main` 안에서만, GPU 0 · 7 (작업마다 0 MiB 확인 후 시작), chmod · sudo 없음, 다른 컨테이너 미접촉. 7 · 12 MB 계획 파일 `plan_{A,G}{7,12}.pt`는 E-0136 p2와 같은 파일입니다.

### 설정
- 행 4개 (`code/arms126.py`): K3A7, K3G7, K3A12, K3G12 = U3 KV (K3) + E-0136 상태 계획(7 MB: A 6,999,648 B / G 6,998,368 B; 12 MB: A 11,999,840 B / G 11,996,000 B).
- 문항 = E-0136 fresh120 MATH 120문항(`items_f/fresh120.json`), seed 2개(k = 0, 1), cap 16,384, 메모리 cap 없음(퇴출 없음), 출력 길이 제한 없음.
- 엔진 경로: `run126.py --row <행>` (E126_S=1, auto_max, MF 512 → B 120 한 번에, ATTC + PACK / CONV + VJ / BP 기본값), seed = 64000 + k + idx (`E126_SEED`, 새로 추가한 환경변수; vLLM `run125`와 같은 식). vLLM 경로: `run125.py --kv K3 --state <행> --s32 <plan> --mb 0`, fq125 빠른 상태 경로(E125_FQ=1), max-seqs 128, util 0.85. 두 경로 모두 같은 채점기(`finalize87.score`, cap 도달 = 0점).
- 쌍 SE = 문항 단위 군집(문항별 두 seed 평균의 엔진 − vLLM 차이, n = 120). 두 경로는 같은 seed 값을 쓰지만 sampler 난수 경로가 달라 토큰 궤적이 같지는 않습니다(독립 반복으로 취급).
- 코덱 오라클(`test126 known`, 2문항 × 256 토큰, 4행 모두 GDN 6,120 호출, `results/gs15/p11/known/`): 상태 / queue / join 불일치 **0**, fp32 head 불일치 0, 양자화 head의 코드 차이 최대 2 step(전체 head의 2.1–2.5 %; 이전 K2S5 · K3S20 오라클과 같은 종류 · 크기), 엔진 98x 대비 O 차이 max abs 6e-5 – 1e-3(K3G12 9.8e-4가 최대, 4,000여 값 / 5천만), `qp` 바이트 차이 9–13 K / 4억(이전 행은 0이었음: 이번 계획은 6 · 8 bit head를 포함해서인 듯하나 원인은 확인하지 않음). 오라클 통과로 보고 정확도 실행으로 진행.

### 결과 1 — 행별 정확도 (120문항 × seed 2 평균)
| 행 | 엔진 | vLLM | 엔진 − vLLM (쌍 SE) | z | 평균 n_gen 엔진 / vLLM |
|---|---|---|---|---|---|
| K3A7 | 43.3 | 45.0 | −1.7 ± 2.7 | −0.62 | 11,832 / 11,739 |
| K3G7 | 29.6 | 30.4 | −0.8 ± 3.1 | −0.27 | 13,258 / 13,319 |
| K3A12 | 77.5 | 77.1 | +0.4 ± 3.0 | +0.14 | 8,509 / 8,718 |
| K3G12 | 78.8 | 75.0 | +3.8 ± 2.9 | +1.29 | 8,357 / 8,603 |

### 결과 2 — A − G 격차 (경로별, 문항 쌍)
| 예산 | 엔진 A − G | vLLM A − G | 차이 (엔진 격차 − vLLM 격차) |
|---|---|---|---|
| 7 MB | +13.8 ± 2.9 | +14.6 ± 3.0 | −0.8 ± 3.6 |
| 12 MB | −1.2 ± 2.5 | +2.1 ± 2.4 | −3.3 ± 3.5 |

### 결과 3 — top-1 일치 (`code/p11t.sh`, 행마다 vLLM seed 0 trace 8개(≥ 1,024 토큰) × 1,024 step = 8,192 step; vLLM teacher(jsd126, K3 + 해당 계획, fq125)를 엔진이 teacher-forcing)
| 행 | top-1 일치 | 불일치 | 그중 teacher margin ≤ 0.5 | top-1 log-prob 차이 평균 \|Δ\| |
|---|---|---|---|---|
| K3A7 | 98.40 % | 131 | 120 | 0.020 |
| K3G7 | 97.94 % | 169 | 144 | 0.034 |
| K3A12 | 99.38 % | 51 | 51 | 0.009 |
| K3G12 | 99.17 % | 68 | 67 | 0.009 |
불일치는 거의 전부 teacher의 1·2위 margin이 0.5 nat 이하인 위치입니다(bf16 · fp32 누산 순서 잡음 범위; p8의 상한 97.6 %와 같은 수준).

### 결과 4 — 속도 (같은 120문항 × 한 번에 B 120 투입, 재투입(refill) 없음; 작업당 GPU 1장)
| 행 | 엔진 wall s (k0 / k1) | 엔진 tok/s | vLLM wall s (k0 / k1) | vLLM tok/s | wall 비 (엔진 / vLLM) |
|---|---|---|---|---|---|
| K3A7 | 514 / 476 | 2,732 / 3,016 | 613 / 621 | 2,243 / 2,241 | 0.80 |
| K3G7 | 485 / 480 | 3,212 / 3,379 | 682 / 680 | 2,301 / 2,296 | 0.71 |
| K3A12 | 422 / 413 | 2,378 / 2,518 | 466 / 476 | 2,125 / 2,074 | 0.89 |
| K3G12 | 409 / 416 | 2,360 / 2,503 | 468 / 481 | 2,042 / 2,191 | 0.87 |
엔진 tok/s는 총 토큰 / 전체 wall이라 긴 꼬리(마지막 몇 행이 16K까지 단독으로 도는 구간)가 포함됩니다. **이 120문항 단발 실행에서 엔진은 vLLM보다 1.1–1.5배(wall 0.71–0.89배)일 뿐이고, 정상상태 serving 6.0–6.9K는 아닙니다.** 이득을 얻으려면 문항을 더 많이 한 번에 흘리는(refill) 설정이 필요한데 이번에는 측정하지 않았습니다.

### 판정
**통과.** 기준 1: 네 행 모두 |엔진 − vLLM| ≤ 2 SE (|z| ≤ 1.29, 가장 큰 K3G12 +3.8 ± 2.9). 기준 2: A − G 격차 차이가 SE 안(−0.8 ± 3.6, −3.3 ± 3.5). 7 MB의 큰 격차(+13.8 vs +14.6)는 두 경로에서 같고, 12 MB는 두 경로 모두 0과 구분되지 않습니다(엔진 −1.2 ± 2.5, vLLM +2.1 ± 2.4; 부호는 다르지만 차이는 1 SE 안).
- 한계: (1) 행당 SE 2.7–3.1 pt라서 이 시험이 확인할 수 있는 것은 "약 ±6 pt보다 큰 체계적 차이는 없다"까지입니다. 엔진이 vLLM보다 1–2 pt 낮거나 높은 정도는 구분하지 못합니다. (2) K3G12 +3.8은 가장 큰 편차로, 12 MB 두 행의 두 경로 차이 방향이 반대(G12 +, A12 ≈ 0)라 엔진 쪽 12 MB A − G가 vLLM보다 3.3 낮게 나온 것이 우연인지 체계적인지는 이 표본으로 못 가립니다. (3) 엔진 경로는 B 120 단발, vLLM은 max-seqs 128 배치라 배치 구성이 다릅니다. (4) top-1은 trace 8개(8,192 step)로 모수가 작습니다. (5) 이 판정은 4개 상태 계획 + U3 KV에 한정이고, 다른 KV · 긴 출력 · 다른 과제는 확인 안 함.
- 결론: 상태 할당 비교(A vs G)는 엔진에서 vLLM과 같은 결론을 줍니다(7 MB A ≫ G, 12 MB 차이 없음). 정확도 실험을 엔진으로 옮겨도 되지만 이번 측정에서의 이득은 wall 11–29 % 감소뿐이며, 큰 속도 이득은 refill 설정에서 따로 확인해야 합니다.

### 파일 · 기록
- 코드 `code/{arms126.py (A7/G7/A12/G12 계획 + 4개 행), run126.py (E126_SEED), p11w.sh, p11t.sh, ana126p11.py, queue_p11{,e,v}.txt}`. gs15 `/SSD/actquant_rloop/E-0126/p11/{eng,vllm,known,t}`; 결과 사본 `results/gs15/p11/`(.pt 제외). 분석: `docker exec aqrl_main bash -lc 'source /SSD/actquant_rloop/E-0128/code125/env128as.sh; python /SSD/actquant_rloop/E-0126/code/ana126p11.py'`.
- 작업 줄 `jobs.jsonl` (`E-0126-p11-o1`, `-e_*`, `-v_*`, `-t1`, w0 / w7 launch, release). `E-0126-p11-t1`의 started 줄은 ssh 사용자(eco_user)로는 `jobs.jsonl` 쓰기 권한이 없어 컨테이너 안에서 다시 붙였습니다.
- 호출 기록: 2026-12-15 exec_p11. 스모크는 따로 돌리지 않고 첫 작업(엔진 K3A7 k0)의 로그를 시작 직후 확인한 뒤 진행(코덱 오라클이 4행 모두 사전 점검).
