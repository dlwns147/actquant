# E-0119 report

## exec_1
Status: **pilot 완료(32 접두사). 판정(verdict)은 내리지 않습니다**(prereg: PARK 타당성 pilot). 네 gate 중 **2개 실패**(0-lag FP32 하한, 적격 개수)입니다. 결과는 맨 아래 §7에 있습니다.
- **사용 자원:** gs15 GPU 0, 1, 2, 4, 5, 7(RTX PRO 6000; GPU 3·6은 다른 사용자). 합계 **1.82 GPU-h**(≤ 8)입니다. 내역: held-out A0 trace 생성 4 × ~23분 = 1.55 GPU-h, smoke 2회 82초, pilot 6 shard 919초. 근거는 `results/gs15/jobs.jsonl`의 end 기록입니다.
- **남은 파일:** `/SSD/actquant_rloop/E-0119`에는 code, logs, items, pilot 행, sel119.json, pilot119.json, gen(A0 trace 1,958개, 139 MB)만 남겼습니다. gen은 적격 집계의 근거 자료입니다(git에는 넣지 않음). triton·vllm 캐시, smoke 출력, smoke용 선택 파일은 지웠습니다. 나머지는 `results/gs15/`로 가져왔습니다.
- **실행 중인 작업:** 없습니다.

### 0. 한 줄 결과
- **완전 고정(full clamp) 아래에서 이식된 recurrent state는 피연산자를 전달하지 못했습니다.** 0-lag FP32 donor 추종은 **0/64**입니다(Wilson 95% [0, 5.7%]). GGA+PW도 0/64입니다.
- **reader는 KV를 따라갔습니다.** 이식 행 62/64가 recipient 값의 변환 f(C)를 답했습니다.
- **과제 자체는 풀 수 있습니다.** 피연산자를 다시 적어 준 explicit 대조는 두 정밀도 모두 98–100%입니다. 고정하지 않은 donor 자신(self) 행도 0-lag에서 63/64입니다.
- **적격 접두사는 932개로 1,024개에 못 미칩니다.** prefix당 비용은 26.5 GPU-s로 기준(≤ 200) 안입니다.
- prereg 결과 규칙에 따르면 **"zero-lag 실패 → 주장 없음, state 보유 피연산자 메커니즘 진행 안 함, D1은 KV 유지(twin K1 종료)"**입니다. 적격 개수 실패도 겹칩니다.

### 1. 구현 (`code/`; E-0111/E-0116/E-0117 파일은 복사만 하고 수정하지 않았습니다)
- **재생 경로:** E-0117 `run117c.py`와 같습니다. HF transformers 5.26(aqrl_main), sdpa, `q35_4b_w4awqclipstd_bf16`(W4 awqclipstd, BF16 저장)을 씁니다. 원본은 `code/run117c_ref.py`로 복사해 두었습니다.
  - KV는 KIVI g128 + Hadamard-256 **KV3**입니다. `fq_reference` 산술과 vllm111 코딩 시점 규칙((g+2)·128 ≤ pos)을 그대로 씁니다.
  - 각 pass 시작 때 위치 카운터(`cumulative_length_linear`)를 t로 되돌립니다. 시작과 끝에서 `get_seq_length()`를 assert합니다(E-0117 위치 버그 대응).
- **GGA+PW writeback:** prompt가 가리킨 E-0096 코드에는 GGA+PW 상태 코덱이 없었습니다(E-0096은 PACE/engine93 경로). 그래서 vLLM fake-quant 실행기와 **같은 산술**을 HF의 1-token GDN 단계에 넣었습니다.
  - 복사한 파일: `vllm111.gdn_decode` / `gdn_prefill_encode` / `decode_store`, `gdn98k._p1/_p2`(GDN 단계 + 코덱 + PureWrite 큐를 하나로 합친 커널), `state98f`(FastStore.enc 'exact', `_dec`), E-0067 `gga_plan.pt`.
  - `torch_recurrent_gated_delta_rule`을 감싸, GGA 행만 코덱 단계를 거치게 했습니다. 다른 행은 HF fp32 단계 그대로입니다.
  - cache에는 코덱의 논리 상태(O + Σ p vᵀ, fp32)를 씁니다. 행당 저장 바이트는 **9,088,000 B**로 E-0108 STC 값과 같습니다.
- **held-out 항목 (`prep119.py`):** hendrycks_math test 5,000개에서 Suite v1 MATH(short200 + e90 + new200 = 600)와 E-0111 pool111_math(2,442)를 idx와 문제 문장 기준으로 뺐습니다. 남은 것은 **1,958개**입니다. Level 3–5만 쓴 pool111 규칙과 달리 모든 Level을 포함합니다(L1 375, L2 756, L3 187, L4 299, L5 341).
- **A0 trace (`gen119.py` = run111b 복사):** vLLM 0.35, arm A0(W4, bf16 KV, fp32 state, 코덱 없음)입니다. 샘플러는 E-0111과 같습니다(T 1, top-p .95, top-k 20, cap 16,384). seed = 119000 + idx, 항목당 1개, max_seqs 256, 4 GPU입니다.
- **적격과 선택 (`sel119.py`, 측정 전에 고정):** 적격 = n_gen ≥ 8,192 + 512 + 1(8K 이력 + 512 lag + 1)입니다. 접두사 절단점 n은 [7,680, 8,192] 안에서 줄바꿈으로 끝나는 마지막 토큰 위치입니다. pilot = sha256(id) 순서로 첫 32개 적격 항목입니다.
- **설계 (`run119.py`, 접두사당):**
  1. 이력(prompt + gen[:n], t = 8,209–8,939)을 prefill합니다(fp32 state). KV는 KV3로 코딩합니다.
  2. **donor 단계(한 배치 7행, 모두 같은 스냅샷에서 출발):**
     - R: recipient, 메모 "M = C", fp32
     - Af / Bf: donor "M = A" / "M = B", fp32 writeback
     - Ag / Bg: 같은 donor, GGA+PW writeback
     - Sf / Sg: sham, 다른 이름 "N = A"
     - GGA 행은 피연산자가 들어오기 **전** 시점(t)의 fp32 state를 인코딩합니다(빈 큐). 이후 모든 토큰이 코덱 writeback입니다.
     - 메모 문장은 "\n\nSide note, an auxiliary value: M = 482.\n\n"(16 토큰, 숫자는 한 자리씩 토큰)입니다. 이어서 trace 뒤 512 토큰을 모든 행에 똑같이 넣습니다. A, B, C는 100–999에서 서로 다르게 독립 추출했습니다.
     - 스냅샷은 lag 0(메모 직후)과 lag 512에서 뜹니다.
  3. **probe 단계(공통 fp32 reader):**
     - 기본 행: neutral, noop(R 자신의 state를 이식 경로로 되넣음), T-Af/Bf/Ag/Bg(**R의 KV + R의 conv 이력 + donor의 recurrent state = full clamp**), sham-f/g, self-Af/Bf/Ag/Bg(donor 자신의 KV/conv/state, 고정 없는 참고값).
     - explicit 행: E-Af/Bf/Ag/Bg(이식은 T와 같고, probe가 "M = <donor 값>"을 다시 적음), E0-A/B(R에 explicit만).
     - probe는 "\n\nQuick check before continuing: M <op> =" 뒤에 ' ' 토큰을 붙인 것입니다. op는 +k, −k, ×m 중 접두사마다 하나를 무작위로 골랐습니다(add 10, sub 11, mul 11).
     - 탐욕 디코딩 16 토큰에서 **첫 정수**를 답으로 봅니다. 답의 첫 위치에서 f(A)/f(B)/f(C) 첫 토큰의 log-prob과 top-5도 기록합니다.
- **smoke 뒤, pilot 측정 전에 바꾼 것 2가지:** MATH train trace 1개(smoke 전용, pilot 단위 아님)로 2회 smoke를 돌렸습니다.
  - (a) Qwen 토크나이저는 " 103"을 ' ' + 숫자로 나눕니다. 그래서 후보 log-prob이 전부 공백 토큰이었습니다. probe 끝에 ' ' 토큰을 붙여 바로 숫자를 읽게 했습니다.
  - (b) explicit 행이 "570 - 84 = 4…"처럼 식을 다시 쓰다가 10 토큰에서 잘렸습니다. 디코드 길이를 16으로 늘렸습니다.
  - 채점 규칙(첫 정수)은 바꾸지 않았습니다. "출력 안 어딘가에 정답 포함" 비율은 보조(서술) 지표로만 기록합니다.

### 2. 정답이 알려진 점검 (smoke와 32 접두사 전부)
| 점검 | 결과 |
|---|---|
| recipient 자신의 state 이식 = no-op(모든 probe 단계 logits 비트 단위 동일) | lag0 32/32, lag512 32/32 (max diff 0.0) |
| 이식 행의 KV·conv = recipient 것, recurrent = donor 것 (`torch.equal`, probe 직전) | plain/explicit × 두 lag 모두 32/32 |
| 고정이 실제로 무언가를 지움: 메모 위치 KV 다름 / lag0 conv 다름 / recurrent 다름 | 32/32, 32/32, 32/32 |
| 이력 구간 KV는 7행 모두 동일 | 32/32 |
| 위치: 각 pass 시작 t′, 끝 t′ + 단계 수 (assert) | 실패 없음 |
| GGA 초기 인코딩: 빈 큐에서 논리 상태 == O (assert), fp32 대비 상대 오차 | 통과, 평균 0.109 |
| GGA 첫 단계: 커널 출력 vs HF fp32 단계(같은 디코딩 state) | 최대 상대 차 2.7e-5 (shard별 첫 접두사 6개) |
| explicit 대조에서 두 정밀도가 모두 답함 | 0-lag 98.4% / 98.4%, 512-lag 100% / 98.4% |
| neutral 실행이 donor 값을 내지 않음 | f(A)·f(B) 0/32 (두 lag) |

### 3. 결과 — 0-lag (단위 = 접두사 × donor 방향, n = 64)
| 행 | 정답 = f(donor) | 비고 |
|---|---|---|
| **T-fp32 (full clamp)** | **0/64**, Wilson [0, 0.057] | 62/64가 f(C)(recipient 값). 양방향 모두 추종한 접두사 0/32, Wilson 상한 0.107 |
| T-GGA+PW | 0/64 | 62/64가 f(C) |
| FP32 − GGA 차이 | 0.0 | 불일치 쌍 0 |
| E-fp32 / E-GGA (explicit) | 63/64 / 63/64 | |
| E0 (이식 없이 explicit) | 64/64 | |
| self-fp32 / self-GGA (고정 없음) | 63/64 / 63/64 | |
| sham-fp32 / sham-GGA (f(A) 출력) | 0/32 / 0/32 | |
| neutral = f(C) | 31/32 | |
- **logit 읽기:** T-fp32 행의 답 첫 위치에서 donor 답 첫 토큰의 평균 log-prob은 **−3.75**, recipient 답 첫 토큰은 **−0.23**입니다. 세 후보의 첫 숫자가 겹치는 접두사가 있어 서술용 값으로만 봅니다.
  - 출력 텍스트를 보면 T 행은 neutral 행과 대부분 같은 문장을 냅니다. 예: 접두사 0의 neutral, T-Af, T-Ag 모두 "691.\nWait, I am just checking the prompt."(f(C) = 691)입니다. self-Af는 "949."(f(A))를 냅니다.
- **세부 분류(D-004):** T-fp32 추종은 op별(add/sub/mul), Level별(1–5), cap 도달/종료 trace별 모두 0입니다. 0이 아닌 칸이 없습니다.

### 4. 결과 — 512-lag (서술용, n = 64)
| 행 | 정답 = f(donor) |
|---|---|
| T-fp32 / T-GGA | 0/64 / 0/64 (FP32 − GGA = 0, 불일치 쌍 0) |
| self-fp32 / self-GGA | 37/64 (57.8%) / 36/64 (56.3%) |
| E-fp32 / E-GGA / E0 | 64/64 / 63/64 / 64/64 |
| neutral = f(C) | 17/32 |
- 512 토큰 뒤에는 고정 없는 donor도 절반 남짓만 답합니다. 틀릴 때는 변환하지 않은 원래 값이나 다른 수를 냅니다. 예: self-Af는 f(A) 18, A 원값 8, 기타 6입니다.
- T 행은 C 원값(11) 또는 f(C)(16–17)를 내고 기타는 4–5입니다. **A 쪽 값은 한 번도 나오지 않았습니다.**
- T-fp32에서 donor 첫 토큰 log-prob은 −3.14, recipient 첫 토큰은 −0.94입니다.
- K1 가설이 요구한 "FP32가 GGA+PW보다 ≥ 10%p"는 측정할 신호 자체가 없습니다(둘 다 0).

### 5. 비용과 바이트
- **charged GPU-s / 접두사:** 평균 **26.5**, 최대 28.3입니다. 내역: prefill 0.8 + donor 구성·512 재생 20.5 + probe 5.2이고, 7행 donor 단계는 직렬 단계 실행입니다. 최대 메모리는 21.5 GiB입니다.
  - 1,024 접두사로 늘리면 7.5 GPU-h가 됩니다. HF reference GDN/conv 경로(fla, causal_conv1d 미설치 fallback) 기준입니다.
- **바이트 (bytes116.Ledger, E-0111 reservation 모델, 가장 긴 probe 길이 9,507 토큰):**
  - KV3 72.29 MB + fp32 state·conv 51.51 MB = **123.80 MB**로 cap 144.83 MB 안입니다.
  - state만 GGA+PW(9.09 MB)로 바꾸면 82.55 MB입니다.
  - 이 pilot은 recipient KV를 전부 유지하는 진단이라 실제 배포 바이트 교환은 아닙니다(K1 arithmetic와 같은 단서).

### 6. 적격 개수 (held-out 1,958개 전부 A0로 생성해 셈)
- **n_gen ≥ 8,705(적격 정의): 932개.** 문자 그대로 "> 8K"(n_gen > 8,192)로 세도 973개입니다. 둘 다 1,024개 미만입니다.
- Level별 적격: L1 91 / L2 291 / L3 89 / L4 186 / L5 275입니다.
- 1,958개 중 **630개(32%)가 16,384 cap에 도달**했습니다. 평균 n_gen은 9,419이고, 적격 932개 중 630개가 cap trace입니다. pilot 32개 중 23개가 cap trace입니다.
  - 쉬운 Level 1–2에서도 긴 trace가 많습니다. 반복·루프 trace가 섞였을 수 있습니다. 접두사의 "추론 단계" 품질은 이번에 따로 검사하지 않았습니다(한계).
- **1,024개를 채우는 방법은 frozen 정의 밖에만 있습니다.** 항목당 두 번째 샘플(독립 단위 아님)이나 MATH train(7,500개, E-0113/E-0117 방식) 같은 것입니다. prereg대로 gate는 실패로 둡니다.

### 7. 한계
- 단위 수가 작습니다(32 접두사 × 2 방향). 다만 0/64는 Wilson 상한 5.7%라서, 20% 하한 gate와는 거리가 멉니다.
- 설계상 recipient KV에는 경쟁 값 C가 있습니다. 그래서 이 결과는 "KV에 다른 값이 있을 때 state가 그것을 이기는가"를 잰 것입니다. KV에 피연산자가 전혀 없을 때 state 단독으로 회수하는지는 재지 않았습니다(prereg 설계 그대로).
- GGA 행과 fp32 행은 GDN 산술 경로가 다릅니다(gdn98k 커널 vs HF torch). 첫 단계 출력 차이는 2.7e-5이고, 두 정밀도의 답은 64쌍 모두 같았습니다.
- 모델 전체는 bf16입니다(E-0117 bf16 경로). 이 효과 크기(0 vs 98%)에서는 bf16 잡음(~0.5 nat/512 tok)이 판단을 바꾸지 못합니다.

### 8. 파일
- 코드: `code/prep119.py`, `gen119.py`(run111b 복사), `vllm111.py`·`gdn98k.py`·`state98f.py`·`bytes116.py`·`tasks_tmpl.py`(복사), `sel119.py`, `run119.py`, `ana119.py`, `smokesel119.py`, `chain119.sh`, `job119.sh`, `x119.sh`, `env119*.sh`
- 결과: `results/gs15/pilot119.json`(요약과 gate), `results/gs15/pilot/*.json`(접두사별 전체 행), `results/gs15/sel119.json`(적격 집계와 32 접두사), `results/gs15/items/held119*.json`, `results/gs15/logs/`

### 9. pilot gate (prereg accept_if)
1. **0-lag FP32 donor 추종 Wilson 95% 하한 > 20%: fail.** 0/64, 하한 **0.0%**(상한 5.7%)입니다. 접두사 단위 양방향 0/32, 상한 10.7%입니다.
2. **explicit-operand ≥ 80% (두 정밀도 모두): pass.** 0-lag FP32 **98.4%**(63/64), GGA+PW **98.4%**(63/64)입니다. 512-lag는 FP32 **100%**(64/64), GGA+PW **98.4%**(63/64)입니다.
3. **적격 held-out 8K+ 접두사 ≥ 1,024: fail.** **932개**입니다(n_gen > 8,192 기준으로도 973개).
4. **charged GPU-s / 접두사 ≤ 200: pass.** 평균 **26.5 s**, 최대 28.3 s입니다.

→ prereg Outcomes: **zero-lag 실패 → 주장 없음, state 보유 피연산자 메커니즘은 진행하지 않음, D1은 KV 유지(twin K1 종료).** 적격 개수 실패도 겹치므로 1,024 접두사 진단은 큐에 넣지 않습니다.
