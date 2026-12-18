# E-0152 report
status: done (p2)
score: Eq. 8 2K late sign accuracy 5/11 (CI 0.17-0.77), 4K 7/11 (0.31-0.89); decision rule (CI lower bound > 0.5 on late) not met -> "not shown". 14/24 exchanges tie within 2 paired SE (test cannot separate models well).

## p1
Base plan, 24 equal-byte exchanges, frozen forecasts (d8072831), replay code (b847a05a).

## p2 (2026-12-18)
- Text: WikiText-2 train parquet read directly (docs at tokens 1,115,000 and 1,277,384, 16,384 tokens; no overlap with E-0144 starts (>=20K) or E-0138 wt2 windows). mkdocs152.py now reads parquet via WT2JSON (system python pyarrow -> json), since the venv lacks datasets/pandas/pyarrow.
- Smoke (1 doc, 512 tokens): ref vs ref JSD 0 (max 0.0), no NaN, probabilities sum to 1. Full run ~3.5-5.5 min per plan for 2 docs x 14,336 tokens (27 runs, ~2.3 GPU-h on GPUs 3-7) -> stop rule not triggered; all 24 exchanges measured.
- Queue bug: first queue152.sh version mis-handled a busy GPU (`$?` after `!`); fixed and relaunched, no run duplicated or lost.
- Results, answer-first write-up: results/probes/p2.md; numbers: results/scores.json. Raw outputs outside the project in /SSD/actquant_rloop/E-0152/{out,jsd,logs}.
- Open: growth as the missing Eq. 8 term is neither supported nor excluded (only 2 growth-head exchanges, 1 decisive).

## p3 (2026-12-18)
- Retrodiction on cached distributions (CPU): D = M + P exactly (checks pass; results/p3_checks.json). M (0.0120) and P (-0.0112) nearly cancel; D (0.00075) is not repeatable across the two documents (Spearman 0.05) while M and P are (0.92, 0.93).
- No Eq. 8 / clean-s0 C or S ranks M positively (S vs M: -0.35/-0.37, Holm n.s.); only the frozen rival "layer of the earlier changed head" ranks M (-0.95) and P (+1.00), Holm 0.006 (exploratory; stratified selection). Branch: state-to-output transfer first; D target limits every model.
- Write-up: results/probes/p3.md; numbers results/p3_results.json, p3_forecasts.json; code code/ana152_p3.py. No GPU, no existing result file edited.

## p4 (2026-12-18): M의 레이어 패턴은 지지집합 전환(U)에서 오는가
JSD = U + H(U = (ln2/2)×한쪽에만 있는 질량, H = 공통 토큰). 직접 계산 H+U가 JSD와 1.1e-16 이내(표본), M/D는 p3 캐시와 일치. **예측 기각**: 이른 변경 레이어와 Spearman — U −0.95, H −0.94 (pooled; doc1 −0.99/−0.99, doc2 −0.91/−0.89), 공분산 몫 U 0.57 / H 0.43, 폭 단계 내부도 동일 방향. D_U, D_H는 문서 간 재현 안 됨(0.09/0.08). 규칙: 경계 전용 경로 종료, 레이어별 전달 + 폭 간 오차 공분산 유도 필요; 할당 후보 승격 없음. 상세 results/probes/p4.md.

## p5 (2026-12-18): 등바이트 교환들의 이동은 공통 방향인가
공통 하류 오차 재추출(J=max(M_i,M_j), G=min/2) vs 독립 전달(J=M_i+M_j, G=0), 예측은 J 계산 전 커밋(f6b0eab9). 276쌍 전부 공통 변경 헤드 없음; J_ii=0, Gram 고유값 모두 양수. **shared redraw 지지**: max 예측 평균 상대오차 2.4%(doc1)/8.6%(doc2) vs 합 예측 62%/77%, max가 276/276쌍에서 더 가까움; r_ij 평균 0.966 (CI 0.95–0.98) / 1.047 (1.00–1.10) → 사전 구간 0.7–1.3 안, 독립(r=0) 배제. 분할(폭 단계, 최초 레이어)·구간(early/late)에서 동일; doc2 late r=1.07로 공식과 완전 일치는 아님. 기준 쪽: cos(A−R,u) ≈ −0.30/−0.32, 평균 D 4.4e-4/1.06e-3(블록 SE의 ~3배; E[D]=0 예측에서 약간 벗어남), 교환 간 D 산포는 SE만의 기대의 ~2배. 경로(KV/상태/bf16) 불명, 할당 후보 승격 없음. 상세 results/probes/p5.md.
