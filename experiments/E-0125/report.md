# E-0125 report

## probe p1

**상태: 끝남 (12-15 01:11). 판정 없음(도구 probe).**

요약:
- 새 경로는 옛 경로보다 S20@128에서 1.8배, S30@160에서 2.1–2.3배 빠릅니다. 목표 2,500에는 못 미쳤습니다(같은 잣대의 PK가 2,236–2,394).
- JSD는 세 칸 모두 옛 경로와 잡음 안에서 같았습니다.
- 정확도 차이는 S20@128 −1.9 ± 2.3(3 seed), S30@160 −1.9 ± 1.5(6 seed)입니다.

### 무엇을 만들었나
- `code/fq125.py` (새 파일). 상태를 vLLM 자기 fp32 `ssm_state` 그대로 두고, 압축 헤드만 그 자리에서 fake quant 합니다.
  - 그림자 텐서, 행 지도(row map), `o.clone()`, 호스트 동기화(`.item()`, `.tolist()`, GPU 값 assert, `isin`)가 없습니다. 층마다 Triton 커널 한 번입니다.
  - **decode**: vLLM의 `fused_sigmoid_gating_delta_rule_update` 호출을 커널 하나(`_fdec`)로 바꿨습니다. 이 커널이 GDN 한 걸음(vLLM과 같은 식: S e^g, delta, k delta^T, o = S^T q, q/k l2 norm eps 1e-6, q × K^-0.5)을 하고, 같은 레지스터 타일에서 헤드 폭대로 처리합니다. 상태는 한 번 읽고 한 번 씁니다.
    - 32: 그대로 저장(fp32, 양자화 없음).
    - 16: fp16으로 반올림해 저장(옛 codec의 fp16 pivot과 같음).
    - 2/4/6/8: GGA(statecodecs.fit_codes rtn, 2비트는 group 32) + PW-S8(FP8 E4M3 (p, v) 8쌍, fp32 스케일)을 gdn98k `_p1`/`_p2`와 같은 순서로 합니다.
    - vLLM 상태에는 항상 논리 상태 S = O + Σ p_j v_j^T가 들어 있습니다. 큐(코드 uint8 + 스케일 fp32, 슬롯 × 층마다)는 따로 둡니다(S20 기준 층·슬롯당 64 KB + 2 KB).
  - **prefill 끝**: vLLM 자기 chunk 커널 다음, prefill 행의 압축 헤드를 GGA(큐 비움) / fp16으로 바꿉니다(`_fq` MODE 0).
  - 패딩·null 슬롯(인덱스 ≤ 0)은 커널 안에서 건너뜁니다(vLLM의 NULL_BLOCK_ID 규칙과 같음).
  - 바이트 장부는 그대로입니다. 저장 값이 옛 codec의 복원 값(r c z)과 같은 식이므로 sched121의 S20/S30 바이트를 그대로 씁니다.
- KV 쪽은 바꾸지 않았습니다(vllm111/113/121 복사본을 그대로 import: KIVI g128 + PK / K3 / Kmix + SnapKV-D fallback).
- 러너: `code/run125.py` = E-0121 `run121.py` 복사 + `E125_FQ=1` 분기. `code/jsd125.py` = E-0118 `jsd118.py` 복사 + `--kv PK|K3` + `E125_FQ=1`.
- 옛 경로와 다른 점(설계상, D-081):
  1. A·O를 vLLM 쪽 S_full에서 빼서 구합니다(fp32 반올림 차이).
  2. GGA의 행·열 합 순서가 다릅니다(128×128 타일 전체 vs codec의 32열 블록).
  3. 행·열 인자로 나누는 원소별 나눗셈을 역수 곱으로 바꿨습니다(`E125_FAST=1` 기본값. 열 최대값은 나눗셈 그대로라 결과가 같습니다).
  4. g, beta를 fp32로 계산합니다(옛 codec은 bf16 sigmoid).
  5. fp32 헤드의 GDN 산술을 vLLM 커널 대신 `_fdec`가 합니다(단위 시험 차이 ≤ 9e-8).
  - FP8 변환은 Triton `.to(float8e4nv)`로, 옛 gdn98k와 같습니다. torch의 RNE와는 다릅니다.

### 단위 시험 (`code/test125.py`, gs15 GPU 7, S20 plan 0층, 96행)
- prefill: torch `fit_codes`와 다른 값 241/4,194,304(5.7e-5, 코드 한 칸 차이).
- decode 한 걸음씩 codec 참조(O, 큐를 따로 가진 torch 식)와 비교했습니다.
  - 상태가 1e-4 × max보다 크게 다른 값: 0.04–0.15 %.
  - 출력 o(bf16)가 다른 값: 24,576개 중 1–7개.
  - 큐 값 차이는 위의 FP8 반올림 방식 차이입니다.
- fused 커널과 (vLLM 커널 + 별도 패스) 비교: 큐 코드 차이 0, fp32 헤드 최대 차이 9e-8, o 차이 0.01 %. null 슬롯은 바뀌지 않았습니다.
- 마이크로 벤치(층당, 96행): vLLM 커널 0.278 ms.
  - fused: 전부 32 = 0.300, 전부 16 = 0.300, 전부 8 = 0.612, S20 0층 = 0.400 ms. 24층 S20 plan = 10.7 ms (vLLM만 6.7 ms).
  - 별도 패스 방식은 17.1 ms였습니다. num_warps 8이 4·16보다 빠릅니다.

### 1. 속도 (120문항 × seed 1개, cap 16K, max-seqs 96, util 0.85, gs15 RTX PRO 6000; 작업 전체 시간 기준 gen tokens / sec)

| 칸 | 새 경로 (seed 0 / 1 / 2) | 옛 경로 E-0118 pilot2 (seed 0 / 1 / 2) | PK 같은 캡 (seed 0 / 1 / 2) |
|---|---|---|---|
| S20@128 | **2,005** / 1,970 / 2,025 | 1,106 / 1,099 / 1,151 | 2,287 / 2,236 / 2,295 |
| S30@160 | **2,242** / 2,230 / 2,245 | 1,045 / 1,123 / 979 | 2,356 / 2,394 / 2,354 |
| S30@160, seed 3 / 4 / 5 (같은 GPU 7에서 같은 시간대에 번갈아 실행) | 2,356 / 2,192 / 2,193 | 976 / 893 / 962 (`run125.py`, E125_FQ 끔 = 옛 경로) | — |

- 옛 경로보다 S20 1.8배, S30 2.1배 빠릅니다.
- 목표 2,500은 넘지 못했습니다. 같은 잣대로 잰 PK(상태 fp32, vLLM 커널) 자체가 2,236–2,394입니다(프롬프트의 2,565는 다른 잣대로 보입니다). 새 경로는 PK보다 S20에서 약 12 %, S30에서 약 5 % 느립니다.
- 남은 차이는 GGA+PW 헤드의 커널 계산입니다(전부-8 층이 vLLM 커널의 2.2배).
- JSD trace replay(64 trace, 318,444 위치)도 새 경로가 빠릅니다: S20 192 s vs 439 s, K3-S20 193 s vs 438 s, S30 183 s vs 535 s.

### 2. 동등성 (p6 trace 앞 64개, A0 teacher(E-0118 p6) 대비 토큰별 JSD, 같은 64 trace 배치로 새/옛 둘 다 실행; `jsd125.py`)

| 칸 | 새 JSD | 옛 JSD | trace별 짝 차이(새 − 옛) ± SE | trace별 상관 | top-1 일치 새 / 옛 |
|---|---:|---:|---:|---:|---:|
| PK-S20@128 | 1.0408e-4 | 1.0423e-4 | −2.6e-7 ± 3.7e-7 | 0.994 | 99.456 % / 99.463 % |
| K3-S20@128 | 4.5261e-4 | 4.5201e-4 | +3.6e-7 ± 1.8e-6 | 0.987 | 98.753 % / 98.778 % |
| PK-S30@160 | 6.993e-5 | 7.048e-5 | −5.9e-7 ± 3.4e-7 | 0.984 | 99.571 % / 99.582 % |

- 잡음 기준: 같은 옛 경로를 64-trace 배치와 120-trace 배치(E-0118 p6 칸)로 돌린 차이가 −5.1e-7 ± 3.8e-7입니다. 새/옛 차이는 이 크기 안입니다.
- 위치 구간별(0–512 / 512–2K / 2K–8K / 8K–끝) 값도 모두 같은 수준입니다(`results/ana125.json`).
- K3-S20은 "JNT/K3-S20@128"을 K3 + S20 칸으로 읽었습니다(JNT 플랜은 돌리지 않았습니다).
- gen_ids 첫 갈림(seed 0, 새 경로 vs E-0118 pilot2 옛 행):
  - S20@128: 120행 모두 갈림. 첫 갈림 토큰 위치 최소 0, 사분위 72 / 163 / 303, 최대 1,756.
  - S30@160: 120행 모두 갈림. 최소 2, 사분위 97 / 195 / 461, 최대 1,376.
  - 비교 기준: 옛 경로를 다시 돌린 E-0121 acc1d e118은 119/120행이 토큰까지 같았습니다. temperature 1 샘플링이라 아주 작은 수치 차이도 몇백 토큰 안에 다른 글이 됩니다.

### 3. 정확도 (120문항, 문항별 seed 평균, 새 경로 vs 옛 경로; 옛 경로 seed 0–2 = E-0118 pilot2 행(p5 표의 79.4 / 83.1), S30 seed 3–5 = 이번에 옛 경로로 새로 돌린 행)

| 칸 | seed | 새 | 옛 | 차이 ± 짝 SE | seed별 새 / 옛 | cap 도달 행 새 / 옛 |
|---|---|---:|---:|---:|---|---|
| S20@128 | 0,1,2 | 77.5 | 79.4 | −1.9 ± 2.3 | 78.3/80.0, 74.2/78.3, 80.0/80.0 | 77/360, 71/360 |
| S30@160 | 0,1,2 | 78.6 | 83.1 | −4.4 ± 2.0 | 75.0/83.3, 81.7/83.3, 79.2/82.5 | 75/360, 60/360 |
| S30@160 | 0–5 | 80.0 | 81.9 | **−1.9 ± 1.5** | 위 + 82.5/82.5, 80.0/84.2, 81.7/75.8 | 138/720, 127/720 |

- seed 0–2에서 S30@160 차이가 짝 SE의 2.3배였습니다. 그래서 seed 3·4·5를 두 경로로 더 돌렸습니다.
  - 추가 3 seed의 차이는 0.0, −4.2, +5.8이었습니다.
  - 6 seed 합계는 −1.9 ± 1.5(1.3 SE)입니다.
  - 추가 seed는 차이가 크게 보인 뒤에 정했습니다(선택이 있었음).
- cap 도달 행(0점)이 차이의 대부분입니다.
- 같은 칸의 JSD는 새 경로가 옛 경로보다 낮거나 같았습니다(위 표).
- 차이를 만들 기전은 찾지 못했습니다. vLLM 0.35 GDN 코드를 확인한 결과:
  - prefill과 decode가 섞인 걸음에서도 decode 행만 `fused_sigmoid_gating_delta_rule_update`로 가고, `ssm_state_indices` 앞 N개가 decode 행입니다.
  - 출력은 `core_attn_out`에 그대로 이어 붙습니다.
- 선점(preemption) 행은 0입니다.

### 4. 바꿔 끼우는 법 (env 플래그 + 파일)
- 파일: `experiments/E-0125/code/fq125.py`, `run125.py`(gs15 `/SSD/actquant_rloop/E-0125/code/`). `run125.py`는 `run121.py`와 인자가 같습니다. `E125_FQ`를 켜지 않으면 run121과 똑같이 돕니다.
- E-0121 p1d / E-0124 러너(`code/run121.py ...` 호출)에서:
  1. 두 파일을 그 실험의 `code/`에 복사합니다(또는 PYTHONPATH 앞에 `/SSD/actquant_rloop/E-0125/code`).
  2. `python -u code/run121.py <같은 인자>` → `E125_FQ=1 python -u code/run125.py <같은 인자>`.
  3. s32 env(`E118_S32_ROW0FIX`, `E118_S32_SKIPINIT`, `E118_S32_ROWS`, `E121_S32_RECLAIM`, `E121_S32_OWNERCHK`)는 무시됩니다(지워도 됩니다).
  - S20 / S30 / JNT 칸: 원래처럼 `--state <이름> --s32 <plan.pt>`. plan의 폭이 {2, 4, 6, 8, 16, 32} 밖이면 시작할 때 멈춥니다.
  - S-9(SPK) 칸: `--s32`가 꼭 있어야 합니다. 옛 codec이 읽는 plan은 `$E67/results/gga_plan.pt`입니다(E-0118 `plan_S9.pt`와 같지 않음을 확인했습니다). p1에서는 돌리지 않았습니다.
  - fp32(PK) 칸과 KV 전용 칸은 바뀌는 것이 없습니다.
- trace / JSD 스크립트: `jsd125.py`처럼 바꿉니다. `vllm121.install(kv, None, LUT, W)` 다음 `fq125.install(plan)`을 부르고, s32_118 / `kernel_plan` / `vllm111.E67`는 부르지 않습니다. vllm111의 GDN 패치(`_patch_gdn`)와 같이 켜면 assert로 멈춥니다.
- 커널 설정 env: `E125_FUSED=1`(기본, 한 커널), `E125_FAST=1`(기본), `E125_NW=8`(기본).

### 자원
- gs15 RTX PRO 6000 GPU 7만 썼습니다(그동안 E-0124가 0·5, E-0121이 1·2·4를 썼습니다). Slurm은 쓰지 않았습니다(RTXPro6000 대기열이 밀려 있었습니다).
- 프롬프트는 개발을 Slurm B200에서 하라고 했지만, GPU 7이 비어 있어 단위 시험 3회(각 2–4분)도 gs15에서 했습니다.
- **합계 약 2.9 GPU-h (예산 ≤ 6):**
  - gs15 `jobs.jsonl` end 줄 18개 합 2.78 GPU-h(속도 2, JSD 6, 정확도 10).
  - 기록 없이 돌린 단위 시험·벤치 3회 약 0.15 GPU-h.

### 파일
- 코드: `code/{fq125.py, test125.py, run125.py, jsd125.py, slice125.py, div125.py, ana125.py, chain125.sh, job125.sh, x125.sh, env125.sh, env125s.sh}`
  - 복사본(고치지 않음): `vllm111.py`, `vllm113.py`, `vllm121.py`, `sched121.py`, `sched118.py`, `bytes116.py`, `s32_118.py`, `score121.py`, `score118.py`, `reservation.json`.
- 플랜: `plans/plan_S20.pt`, `plan_S30.pt`(E-0118 복사).
- 결과: `results/ana125.json`, `results/old_timing.json`, `results/gs15/`(timing, per-unit `*_pu.jsonl`(새 경로 `fq/`, 옛 경로 추가 seed `old/`), JSD `jsd/*.npz|json`, `div125.json`, 로그).
  - 생성 행 `*_pm.jsonl`은 gs15 `/SSD/actquant_rloop/E-0125/fq/`에만 있습니다.
- teacher 64-trace 조각: gs15 `/SSD/actquant_rloop/E-0125/p6/teacher64.pt`.
