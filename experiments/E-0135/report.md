# E-0135 보고

## probe p1 — K3 step 0 (천장): 퇴출 없는 K3-S30 대 SnapKV-D 96 MB

**상태 (12-15, exec_p1): `done` — 판정 STOP (prereg step 0 정지 규칙). GPU ≈ 0.3 GPU-h (스모크 ≈ 0.03 + 본 실행 2작업 × 약 7.7 min), gs15 GPU 4 · 5 (실행 전 비어 있음 확인).**

**결정 줄: STOP — capped − uncapped = −2.1 ± 1.8 pt (> −3, 퇴출 여유 없음). Step 1 · 2는 하지 않았습니다. GPU 0.3 / 8 GPU-h.**

### 방법
- 셀: K3 KV + S30 상태(E125_FQ 빠른 경로, `run125.py`, cap 16,384 생성), dev 문항 = E-0121 pilot118(120문항 표기와 같은 목록, 행 120문항 × seed), seed 0 · 1.
- 퇴출 없음(uncapped): `--mb 0`(예산 1e4 MB, LUT 없음) 새 실행 2작업, `code/p0.sh`; 스모크(2문항, cap 1024) 통과 후 실행. 두 작업 rc 0, `over_rows` 0.
- 퇴출 있음(capped, SnapKV-D, 96 MB): 기존 E-0128 p3e 행 `K3-S30_m96_k{0,1,2}` 재사용(같은 경로 · 문항 · seed 0–1 짝). 새로 만든 행 없음.
- 분석: `code/ana_p0.py`, 결과 `results/p1/ana_p0.txt`, (문항, seed) 쌍, 문항 평균 차이의 문항 군집 SE.

### 결과
| 칸 | 행 | 정확도 % |
|---|---|---|
| K3-S30 uncapped (새) | 240 | 82.1 |
| K3-S30 96 MB capped, seed 0–1 (재사용) | 240 | 80.0 |
| (참고) capped seed 0–2 | 360 | 78.1 |

- capped − uncapped (짝, 120문항): **−2.1 ± 1.8 pt** → 규칙 "capped − uncapped > −3이면 정지"에 해당.
- cap hit: uncapped 16.7 %, capped 18.3 %. capped 퇴출 round 평균 26.2/행.

### 판정 / 해석
- **STOP.** 96 MB에서 SnapKV-D가 이미 퇴출 없는 상한과 2 pt 안에 있어, 퇴출 규칙을 바꿔서 얻을 수 있는 최대 이득이 목표 +3보다 작습니다(상한 점추정 +2.1, 1 SE 위 +3.9로 SE가 커서 "+3 불가능"을 증명하지는 못합니다).
- 한계: seed 2개 × 120문항(SE 1.8). capped 쪽 seed 2는 짝이 없어 뺐고(seed 0–2 평균은 78.1로 더 낮아 격차가 −4.0이 되지만 seed가 다른 비교라 쓰지 않음). 두 칸은 배치 구성이 달라 같은 seed여도 경로가 같지 않습니다. 이 STOP은 prereg 규칙을 그대로 적용한 결과이며 AvoKV-E · R-KV · GDN 항은 시험하지 않았습니다.

### 기록
- 새 파일: `code/{p0.sh, ana_p0.py}`, `results/p1/`. gs15 `/SSD/actquant_rloop/E-0135/{acc0, logs, jobs_gs15.jsonl}`.
- 재개: `bash code/p0.sh <gpu> <MB> <seed>` (gs15 aqrl_main); 분석 `python3 code/ana_p0.py`.
