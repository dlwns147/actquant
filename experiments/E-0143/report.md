# E-0143 p1 report — STB-M1 (stb1 지역 성장 구간 적합)

**답:** stage 1에서 중단("features insufficient"). L21 h1/h29 × 폭 2·3·4 (trace 0, 4,096)에서 λ₄₀₉₆ = 5.62e-4보다 좁은 지역이 0개다(최소 1.55e-3, 2.8배). 6셀 × 두 horizon 모두 STB-1과 수축 경쟁 모형이 undecided이고 갈리는 셀은 0개다.

- 같음: review_2의 지적(토큰별 구간이 저비트에서 너무 넓다).
- 다름: 예측(적어도 한 지역이 판정 가능)은 불성립. A2의 일반 동차성과 endpoint 보존도 GGA+PW에서 불성립(γ = 4^±5만 정확).
- 한계: trace 1개, 관측 min–max, 정한 feature 분할에 한정. stage 2는 돌리지 않았고 보류 head는 건드리지 않았다.
- 집계 npz: `results/p5_cells.npz`. 상세: `results/probes/p5.md`.

## p2 — 창 전이곱 상한 (review_3의 확인)

**답:** 창 상한도 너무 느슨하다: STB-1 중단. 6셀 × w ∈ {64,128,256,512} 모두 K_T > √99 (최소 111, h29 4bit; h1은 674 이상).

- 다름: 예측(한 셀 이상이 K_T ≤ √99)은 불성립.
- 같음: p1의 6셀 미결정.
- 한계: ‖Φ‖₂ × (J_max, s_min) 형태의 상한에 한정. trace 1개, head 2개.
- 상세: `results/probes/p6.md`, 수치: `results/p6_win.json`.
