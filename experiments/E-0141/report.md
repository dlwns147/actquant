status: done        # REJECT (feasibility oracle); closed 12-18 03:35 KST, outcome in knowledge/outcomes.jsonl

# E-0141

**답:** 같은 바이트의 정적 rank 20 대비, 링(rank 16 + 최근 4 write)의 오차 감소는 2-8K와 8-16K에서 readout 1.20-1.22배, rollout write 0.90-0.91배입니다 (필요 1.5배). rank 21 대비는 1.17-1.19배와 0.85-0.86배입니다.

- (a) 대 (b): 다름. readout과 erase는 링이 약간 낫고, write는 링이 나쁩니다.
- (a) 대 (c) rank 16: 다름. 링이 1.10-1.34배 낫습니다.
- teacher-forced 대 rollout: 거의 동일합니다.
- 큰 이득은 decay < 0.9 head에만 있습니다 (readout 2.6배). decay ≥ 0.999 head에서는 링이 나쁩니다 (0.89배).
- 주의: head별 비율의 기하평균을 쓰면 1.5를 넘습니다 (1.51-1.60). 작은 decay head의 극단 비율 때문이며 중앙값은 1.05-1.08입니다. 판정은 등록된 byte-weighted 평균 기준입니다.
- setup check 통과 (최대 상대오차 8.8e-5).

상세: `results/probes/p1.md`.
