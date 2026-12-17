# E-0139 p1 report

**답:** exact codec replay는 2–3 bit에서 head 가격의 **전체 순위는 거의 그대로**(Spearman 0.949 / 0.951) 두지만, **밴드 안 상위 20 % 집합은 바꾼다**(밴드 6–11: 28 % / 33 %, 18–23: 23 % / 20.5 % 바뀜)고 가격 규모는 one-step보다 130–270배 작다. 중단 조건(Spearman ≥ 0.95 두 폭 AND 모든 밴드 변화 ≤ 20 %)은 **충족되지 않았다 → stage 1 진행 가능.** 단 폭 3의 Spearman은 경계(0.9506)이고 밴드 판정은 head 1개(2.6 %p)에 민감하다.

- 같음: 전체 Spearman(경계), 밴드 0–5와 12–17의 상위 집합(변화 15–18 %).
- 다름: 밴드 6–11, 18–23의 상위 집합; 층 안 head 순위(평균 Spearman 0.94, 최소 0.76); 가격 규모(replay ≈ one-step의 0.4–0.7 %); stuck 비율과 가격비의 상관 −0.77 / −0.82(one-step이 stuck 많은 head를 과대평가).
- 항목 목록: 안 건드린 MATH test 항목 T1 2,530 / T2 4,338 / T3 1,808(≥ 238 충족; T3가 보수적 기준). 상세·manifest 목록은 results/probes/p1.md.
- 자원 ≈ 0.6 GPU-h(gs15 GPU 4). 자세한 표·설정 검사·배포 경로 대비 차이: `results/probes/p1.md`.
