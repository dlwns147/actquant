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
status: **running** (작성 시점 12-15 00:0x). 커널 결과는 H200 개발 실행만 있음 (아래 표). gs15 GPU 7 chain (커널 bench + 엔진 tok/s 8개 + oracle)은 E-0125 chain이 GPU 7을 쓰는 동안 대기 중; 끝나면 chain126이 results/gs15를 가져오고 results/p2/summary_gs15.md를 씀. D-101: bar가 아니라 한계까지. D-102: gs15 GPU 7.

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
- codes 전체 226,492,416개 (3 step × 512행). FD 이외 변형의 codes 차이는 모두 최대 1–2 step.
- H200은 RTX PRO 6000과 다른 GPU (p1 RTX base 2.35 ms vs H200 3.17 ms): 순위만 참고. 최종 수치는 gs15 s1.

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
     s1이 done일 때만 sbe / smax / known 실행. (처음 넣은 sbe = RC+DX+WP, smax = RC+WP+FQ+FD 고정 설정은 H200 결과를 보고 chain 시작 전에 auto 설정으로 바꿈; 첫 줄은 그대로.)
2. **codec 연산 줄이기: gdn126s.py** (gdn126._stx 복사 + constexpr switch; 모두 off = gdn126 base와 bitwise 같음, 측정 확인)
   - **RC**: 4/6/8-bit head가 O′를 fp32 scratch X에 쓰지 않음 (head-row당 64 KiB 쓰기 + 읽기 제거). pass 2에서 옛 codes를 다시 decode해 같은 식으로 O′를 다시 계산. 행 factor 저장은 마지막 block 뒤로. (k / bk를 두 번째 loop에서 다시 쓰면 Triton RemoveLayoutConversions가 "operand does not dominate" 오류 → k를 다시 load.)
   - **DX**: encoder의 원소별 IEEE 나눗셈 3개 → y = RN(1/d) (행/열당 1번) + q0 = x·y, q = fma(fma(−q0, d, x), y, q0).
   - **WP**: codes를 int32 word로 pack / unpack (8-bit 4개, 4-bit 8개, 2-bit 16개, 6-bit 16개 = word 3개). numpy로 packed98.pack_codes byte 배치와 같은 word인지 확인 (2/4/6/8-bit 일치); GPU에서 codes 0 차이.
   - FQ, FD (p1과 같음), class별 num_warps, class별 전체 설정 (`per`, `VARS`, `per_from`).
   - bench126s.py: 변형 12개 (위 + DX+FQ) × eq (o, tensor별 byte, codes 차이 개수 / 최대 step, aux 값) / class ms (NW 2/4/8) / 층 ms (128, 512행) / auto 설정 3개 / 계획별 codec ms/step (S5 / S20 / S30 / J128L16; 계획 부분은 NC가 constexpr라 층 × 변형마다 compile → B126_PLANVARS로 base, dx, fqfd, rcdxwpfq + auto만).
   - engine98y: E126_S=1이면 gdn126s (E126_RC / E126_DX / E126_WP / E126_NWC, 또는 E126_AUTO="<bench126s json>:<auto_be|auto_nc|auto_max>"), 기본값 off → p1 동작 그대로.
3. **Slurm hp (개발, H200 n125)**: E-0126-p2-s1hp, -s2hp (bench126s; RC compile 오류로 실패 2번), -s3hp (수정 후, 위 표; 계획 부분 진행 중), E-0126-p2-knownhp (엔진 oracle, sbe = RC+DX+WP로 K2S5 / S20 / K3S20, smax = RC+WP+FQ+FD로 K2S5 / S20; done, 표는 파일 끝).
4. p1에서 Slurm RTXPro6000에 대기하던 엔진 벤치 4개 (1781711–1781714)는 시작 전이라 취소하고 gs15 chain으로 옮김 (jobs.jsonl에 cancelled 줄). E-0126-p1-k3rtx (커널 bench, 한 launch 변형)는 그대로 대기.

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
- p2 사용: Slurm H200 knownhp 0.13 h, s1hp / s2hp < 0.01 h, s3hp 약 0.4 h (진행 중) → 약 0.55 h. 예상 추가: gs15 chain 약 2.5 h (커널 bench ~0.4 h + 엔진 8개 × ~0.25 h + oracle ~0.1 h). 합 약 3 h (예산 15 h).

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

### helper 집계 p2 Slurm (자동, 12-14 23:56; 해석 없음, 표만)
## 2026-12-14T23:56:27+09:00 helper126p2: E-0126-p2-s3hp:1782282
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
