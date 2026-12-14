# E-0122 보고

## probe p1
상태: **GPU 대기 중, 판정 없음(exec_p1, 12-14 19:2x).** gs15 GPU 0·1·2·4·5·7이 E-0121 p1c 작업(`run121.py` 6개, 18:4x 시작)에 모두 쓰이고 있어서, 아직 생성(A0 trace)을 시작하지 못했습니다. 도우미 `drive122`(pid 3983789, 12-15 03:55까지, 60초마다 한 줄, `process/helpers/E-0122-drive122.log`)가 GPU가 비는 대로 차례로 돌립니다: (A) 생성 6조각 → (B) trace 고르기 → (C) smoke → (D) teacher와 칸. 아직 측정값은 없습니다.

### 사실 (1) 프롬프트 모음
- **고른 것:** `agentica-org/DeepScaleR-Preview-Dataset`(`deepscaler.json`, 40,315문항: problem / answer / solution). gs15 `/SSD/huggingface/datasets/agentica-org___DeepScaleR-Preview-Dataset`. 디스크에 맞는 모음이 없어서(MATH, MATH-500, AIME, GSM8K 계열, miniF2F만 있음) gs15 aqrl_main에서 `HF_HUB_OFFLINE=0`으로 내려받았습니다(21 MB, 로그인 노드에서는 받지 않음).
- **벤치마크가 아닌 이유:** 공개 수학 **학습용** 모음이고 시험 분할이 없습니다. AIME 2024·2025, MATH-500, GSM8K, GPQA, LongBench, RULER는 들어 있지 않습니다. 다만 출처에 옛 AIME·AMC 문제(2023 이전)가 섞여 있다고 알려져 있어 완전히 벤치마크와 분리되었다고는 말하지 않습니다(D-052: 가장 나은 기본값으로 정하고 기록).
- **걸러낸 것(`code/prep122.py`):** 정규화한 문제 본문이 MATH(train + test 전 과목) 문제와 같은 것(E-0118 dev 문항 포함), 중복, 정답 없는 것을 뺐습니다. 40,315 → 31,758문항(MATH 문제 12,498개와 대조). sha256(문제) 순서로 잠그고 `id = dsr|<위치>`, `idx = 400000 + 위치`, 앞 3,000개를 `items/pool122.json`에, 그중 앞 1,200개를 첫 생성에 씁니다.
- **프롬프트:** E-0118 MATH와 같은 문구(`문제\n\nPlease reason step by step, and put your final answer within \boxed{}.`), chat template, thinking 켬.

### 사실 (2) 코드(`code/`; E-0118 코드는 고치지 않고 통째로 복사)
- 새 이름: `gen122.py`(gen118 + `dsr|` id), `trace122.py`(60개 8–12K + 60개 12–16K를 sha256 순서로 고름, finish = stop만), `jsd122.py`(jsd118 + `--items`), `chk122.py`, `smk122.sh`, `disp122.py`·`drive122.py`(큐), `ana122.py`(분석), `env122v.sh`·`job122.sh`·`x122.sh`, `prep122.py`. 모두 `py_compile` 통과.
- 설정은 E-0118 스크리닝과 같습니다: A0(bf16 KV + fp32 상태), T 1, top-p .95, top-k 20, cap 16,384, max-seqs 256, seed 122000 + idx, k 0.
- 칸: p6의 41칸(정확도 있는 칸)과 같은 팔·cap·플랜. p6의 정답 검사 2칸(ALL32f@128, PKref@192)은 예산 때문에 돌리지 않고, smoke의 "A0 학생 = JSD 0"만 확인합니다. s32 팔은 `E118_S32_ROW0FIX=1`.
- **예산 판단:** p6 칸 41개가 trace 993K토큰에서 약 8.5 GPU-h였고, 이번 trace는 8–16K라 토큰이 1.4배 이상입니다. 그대로면 칸 합이 10 GPU-h를 넘으므로, 도우미는 총 10 GPU-h(생성 포함)에 닿으면 멈춥니다. 순서는 PK·S-9·S15·S20·S25 → S30 → S40·S50(값싼 것부터)이고 못 돌린 칸은 로그 끝줄에 남습니다.

### 사실 (1b) 실행 중 일어난 일
- 생성 첫 시도 2번은 시작 직후 죽었습니다(작업 `E-0122-p1-gen-s0..5`: 코드를 `/root`에서 시작해 `gen122.py`를 못 찾음, `E-0122-p1-gen2-s0..5`: `dsr|` id를 MATH 프롬프트로 인식하지 못해 KeyError). 둘 다 고쳤고(`job122.sh`의 `cd`, `gen122.py`의 id 접두사) 새 이름 `E-0122-p1-gen3-s*`로 다시 넣습니다. 이 12줄의 GPU 시간은 합쳐서 약 0.02 GPU-h입니다.
- 19:0x–20:05 사이 GPU 0·1·2·4·5·7이 계속 E-0121 p1c 작업(`run121.py`, 칸이 끝나면 바로 다음 칸)에 차 있었고, 다른 사용자 GPU 3·6은 건드리지 않았습니다. E-0121 칸이 모두 끝날 때까지(약 1시간 이상 더) 기다려야 할 수 있습니다.
- 대기 중 도우미 상한을 5 h에서 8 h로 늘리려고 제 PID 3734647만 kill하고 다시 띄웠습니다.

### 사실 (1c) exec_p1b (12-14 20:5x): 겹침 사고와 재시작
- drive122가 E-0121 p1c 작업과 같은 순간에 "빈" GPU를 골라 겹쳤습니다. `gen3-s1`은 GPU 7에서 `GPU driver error 2: out of memory`로 죽었고(생성 토큰 0), `gen3-s0`은 GPU 0에서 run121 칸과 같이 돌다 PI가 kill했습니다(이때 `screen/A0_s0_pm.jsonl` 13 MB가 남음; gen122는 끝난 (id,k)를 건너뛰므로 `gen4-s0`이 이어서 합니다). drive122 helper(3983789/90)도 PI가 종료했습니다. 두 run 모두 jobs.jsonl에 end 줄이 있습니다(gen3-s1 failed, gen3-s0 cancelled).
- 새 도우미 `code/drive122b.py`(pid 4173792, `timeout 9h`, 로그 `process/helpers/E-0122-drive122b.log`, 120초마다 두 줄): ① E-0121 p1c가 끝날 때까지 대기. 조건은 gs15에 `run121.py` 프로세스 0개 **그리고** E-0121 `fin1c.log` 마지막 줄이 `workers_finished 6/6` 또는 `final done`. 현재 로그로 시험: run121 프로세스 6개, fin1c 0/6 → 대기(정상). ② 그 뒤 GPU 0,1,2,4,5,7 중 사용량 < 1 GB·프로세스 없음만, GPU당 1작업, 매 launch 직전에 nvidia-smi와 run121 유무를 다시 확인. ③ gen4-s0..5 → trace → smoke → teacher → 41칸(총 10 GPU-h에서 중단, 이전과 같음).
- jobs.jsonl: gen4-*·smoke·teacher·note에 eta 줄 추가(gen4 01:30, smoke 02:00, teacher 03:00, 전체 12-15 04:30 예상; E-0121 p1c eta ~23:30 기준). 
- 지금까지 E-0122 GPU 사용: 약 0.03 GPU-h. 측정값 없음, 판정 없음.

### 남은 일
- `drive122b`가 끝나면 `ana122.py`로 `results/probes/p1_tables.md`를 만들고 이 절에 사실 (3) 결과와 GPU-h를 적습니다.

### 호출 기록
- 2026-12-14 exec_p1 (sonnet): 프롬프트 모음 선택, 코드 준비, 도우미 시작. GPU가 비기를 기다리는 중.
- 2026-12-14 exec_p1b (sonnet): 겹침 사고 정리, 대기형 도우미 drive122b 시작(E-0121 p1c 종료 대기). GPU 작업은 아직 시작 전.

## probe p2 (분석, 12-15, exec_p2; CPU만, GPU 사용 없음)
상태: 끝난 칸만으로 prereg "Read"를 그대로 계산했습니다. 서술일 뿐 판정(WIN/KILL)은 없습니다. 결과: `results/probes/p2_tables.md`, `results/p2_ana.json`. 분석 스크립트는 `code/ana122.py`에서 입력 확장자(`.pt`→`.json/.npz`)만 바꾼 사본(스크래치패드 `ana122s.py`)을 썼고, numpy/scipy는 로그인 노드에 없어 `pip --target`으로 받아 썼습니다. `code/ana122.py` 자체는 고치지 않았습니다.

### 사실
- **칸:** 계획 41칸 중 **32칸 점수화**(120 trace, 1,461,524토큰). 드라이버가 예산 10 GPU-h(사용 9.88)에서 멈춰 **9칸 미실행**: S30@144, S30@160, S30@192, S40@112, S40@128, S40@144, S40@160, S50@112, S50@144. (jobs.jsonl의 "40 done"에는 생성·teacher 등 칸이 아닌 작업이 포함되어 칸은 32개.) `x122.sh pull`은 vllm_cache 권한 오류로 rsync code 23을 냈지만 결과 파일은 모두 받았습니다.
- **풀링 Spearman (32칸), 새 trace JSD vs:**

| 변형 | p6 last512 | p6 whole | p5 정확도 |
|---|---|---|---|
| last512 | +0.970 | +0.868 | **-0.945** |
| pos8-16K | +0.998 | +0.949 | -0.943 |
| whole | +0.964 | +0.989 | -0.894 |

  참고: p6 last512 vs 정확도는 같은 32칸에서 -0.945로 새 last512와 같습니다.
- **cap별 (정확도 argmax / p6 argmin / 새 last512 argmin):** 80 SPK/SPK/SPK, 96 S20/S20/SPK, 112 S20/S15/S15, 128 S20/S20/S20, 144 S20/S20/S15, 160 S20/S20/S20, 192 PK/PK/PK. 새 last512 argmin = p6 argmin **5/7** cap, = 정확도 argmax **4/7** cap. pos8-16K argmin은 정확도 argmax와 **6/7** cap에서 일치합니다(112만 S15로 어긋남). cap 내 Spearman(새 last512 vs 정확도)은 -0.66 ~ -1.0(192는 2칸이라 n/a).
- **trace 수 부트스트랩 (last512, 200회):** 풀링 rho는 30/60/120개 모두 -0.944~-0.945(5–95% 폭 ≤0.014)로 거의 같습니다. 새 argmin이 전체-120 argmin과 같은 비율은 30개에서 144 cap만 0.67, 96 cap 0.94, 나머지 1.00; 60·120개는 144 cap 0.81, 나머지 1.00. 정확도 argmax와의 일치는 trace 수와 무관하게 cap별로 고정(96·112는 0, 144는 0.18~0.33): 불일치는 표본 크기가 아니라 점수 자체의 편향입니다.
- **SPK 편향:** SPK 칸은 whole·pos8-16K JSD가 cap과 무관하게 ~3.2e-3으로 평평하고 last512만 cap에 따라 줄어듭니다. 96 cap에서 새 last512는 SPK 7.94 < S20 8.42로 SPK를 고르지만 p6는 S20 3.86 < SPK 4.34로 S20을 고릅니다(정확도도 S20). 즉 last512는 SPK 쪽으로 기울고 pos8-16K는 그렇지 않습니다.

### 빠진 칸이 결론에 미치는 영향
- **의존함:** p6 기준 S30이 정확도 최고인 cap이 160(S30 83.1 > S20 80.8)과 192(S30 82.5 > PK 81.1)인데 두 칸이 없어서, 위 표의 160·192 "정확도 argmax"(S20, PK)와 p6 argmin(S20, PK)은 **S30을 뺀 값**입니다. 이 두 cap의 argmin·argmax 일치(5/7, 4/7 중 일부)는 완전한 비교가 아닙니다. 풀링 Spearman도 S30@144/160/192, S40, S50(고-JSD 쪽 칸)이 빠져 범위가 좁아졌습니다.
- **의존하지 않음:** 풀링 순위 상관이 높다는 점(-0.945)과 trace 수가 30개로도 충분하다는 점은 칸 32개 안에서 안정적이며, 80–144 cap의 결과도 S30/S40/S50 부재의 영향이 작아 보입니다(p6에서 이 cap들의 정확도 최고는 S20이었고 S40/S50은 모두 S20보다 낮았음).
- 이 JSD는 trace 재생(replay)에서 나왔습니다. D-108(12-15)이 새 점수 산정에 decode 재생을 금지하므로 이 결과는 **옛 프로토콜의 기록**일 뿐 새 점수 근거로 쓰지 않습니다.

finding: 비벤치마크 trace(DeepScaleR, 120개)의 last512/pos8-16K JSD는 32칸 풀링에서 p6(MATH trace) 순위와 ρ=+0.97/+0.998, 정확도와 ρ=-0.945(p6와 동일)로 일치하지만, cap별 last512 argmin은 정확도 argmax와 4/7(pos8-16K는 6/7)만 일치(96·112·144에서 어긋남)하고 160·192의 S30 칸이 없어 완전한 argmax 비교는 불가하며, trace 30개와 120개의 차이는 거의 없다.

### 호출 기록
- 2026-12-15 exec_p2 (sonnet): CPU 분석, 위 절 작성.
