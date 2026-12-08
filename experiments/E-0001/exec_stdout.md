All four blocking audit issues are fixed and the inventory and audit were rerun. The outcome is still **I (inconclusive)**: the grid arm has no verdict outputs (HELMET-200 + LongBench-16K) at any of the 10 budgets.

**Fixes, one per audit issue:**
1. **Job logs:** all logs were already in `results/jobs/`. A new manifest, `results/jobs_manifest.json`, links every job to its log (with sha256) and to the output files it produced. The round-0 outputs were moved to `results/round0/`.
2. **Freshness:**
   - A group of stored outputs now counts as exposed only if every prompt hash is reproduced, the stored source ids match row by row, or every candidate setting selects the same items.
   - Ambiguous groups and unreadable inputs count as unresolved; this run had none of either.
   - Questions seen as in-prompt examples are excluded from the fresh count. This drops kilt_popqa from 3 to 0 fresh clusters.
3. **Sampling units:** LongBench resampling now uses the inventory clusters (same document or same query = one cluster). Duplicate rows keep their multiplicity, and every resampling build checks that the full row multiset per task matches across arms and budgets. The deduplicated rule stays only in the C-0001 interval replay.
4. **Sanity gate:** the sanity tests now run on the same data and design as the decision they gate. The outcome is assigned only after all checks pass, and all seed curves and planted gains are saved.

**Results:**
- **Inventory:** 12 required tasks now have 0 eligible fresh clusters (previously 11), and no task has unresolved rows.
- **Exploratory proxy check** (not part of the decision): the planted-arm check now passes, with a worst gap of 0.0497 against a 0.05 limit. The proxy class is C on all 3 seeds. The margin needed for 80% power is 1.39–1.77 macro points across the five source arms.

**Two process issues:**
- **Missing job record:** the local wrapper waiting on the full inventory job (1698443) hit the 2-hour tool limit while the SLURM job kept running. I appended its `jobs.jsonl` record by hand and marked it as manual.
- **CPU budget:** the prereg allows 4 h. Round 0 had already used 6.71 h, and this round added about 3.5 h.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0001/results
sanity_test_passed: true
deviations:
  - "D1 exploratory proxy OC (HELMET-50 + LB16K residuals at verdict size) added; never feeds the outcome; KA4-KA6 exercised there because the primary design was not reached"
  - "D2 CPU budget exceeded: about 6.71 h in round 0 plus about 3.5 h in round 1, against the prereg's 4 h"
  - "D3 smoke runs used SMOKE mode (task subset, R=200) rather than one item"
  - "D4 implementation choices: identity routes for HELMET group resolution incl. a per-length hash fallback; LongBench resampling units = inventory clusters; duplicate rows paired by occurrence order; hash rows without a task name reported, not counted as task-unresolved"
  - "D5 jobs.jsonl record for SLURM job 1698443 appended manually (wrapper stopped at the tool time limit; job completed with rc 0)"
changed_files_outside_experiment:
  - search/tests/rloop/e0001_inventory_v2.py
  - search/tests/rloop/e0001_audit_v2.py
  - search/PROJECT.md
summary: "Round-1 fixes applied and rerun: outcome I (grid has no HELMET-200 outputs at any budget); 12 required tasks have 0 verified-fresh clusters (popqa now 0); proxy KA5 0.0497 passes; proxy class C on all seeds"
```

~~~brief
**What changed.** 4건의 차단 이슈를 고친 뒤 재실행했고, 결과는 여전히 I(결론 불가)입니다. 판정에 필요한 grid의 HELMET-200 출력이 10개 budget 어디에도 없기 때문입니다. 시연 예시(in-prompt demo)로 이미 쓰인 질문을 fresh에서 빼자 kilt_popqa의 fresh cluster가 3개에서 0개로 줄었습니다. 그 결과 eligible fresh cluster가 0개인 필수 task는 11개에서 12개가 되었습니다.

**What was run.** 모두 CPU, GPU 0시간입니다.
- inventory(이전에 노출되지 않은 평가 문항 집계) 수정판을 재실행했습니다. 이제 한 출력 그룹은 행 단위 식별이 증명될 때만 "노출됨"으로 인정됩니다. 식별 방법은 prompt hash 재현, 저장된 source id 일치, 또는 모든 후보 설정이 같은 문항을 고르는 경우입니다. 그 외에는 미해결로 셉니다.
- audit(과거 출력 재채점과 §7 판정 규칙의 검정력 시뮬레이션) 수정판을 재실행했습니다. 중복 행의 개수를 보존하고, LongBench는 같은 문서나 같은 질문을 하나의 cluster로 묶어 재표집합니다. 최종 결과는 모든 sanity test를 마친 뒤에만 정합니다.
- 각 작업의 로그와 산출 파일을 연결한 manifest를 추가했습니다.

**Result.**
- 판정 결과: I. 미리 정한 판정 순서(prereg)에서 B 조건(fresh 0개인 task 존재)보다 I가 앞섭니다.
- 탐색용 대체 분석(판정에는 반영하지 않음): HELMET-50 + LongBench-16K 데이터로 계산했습니다. 80% 검정력에 필요한 마진(δ80)은 source arm별로 1.39–1.77 macro point이고, 분류는 3개 seed 모두 C(분산 한계)입니다.
- 비교 기준선: 독립성을 가정한 단순 계산의 δ80은 1.32입니다.

**Checks.**
- KA1(사용된 문항 판별), KA2(기록 점수 재현과 C-0001 구간 재현), KA3(자기 자신과의 비교) 모두 통과했습니다.
- 대체 분석에서 KA4(재중심화), KA5(심어 둔 가상 arm의 시뮬레이션과 해석해 비교), KA6(seed 간 일치)도 통과했습니다. KA5의 최대 차이는 0.0497로 기준 0.05 이내입니다(이전 라운드에서는 0.0513로 실패).
- prereg 파일은 변경하지 않았습니다.

**Caveats.**
- CPU 사용량이 prereg 한도 4시간을 넘었습니다. 지난 라운드 6.71시간에 이번 라운드 약 3.5시간이 더해졌습니다.
- 전체 inventory 작업 1건은 대기 도구의 시간 제한 때문에 실행 기록을 수동으로 추가했습니다.
- 출력 그룹 30개 중 12개는 행 수가 맞는 후보 설정이 하나뿐이었습니다. 이 경우는 행 단위 식별이 증명된 것이 아니라 후보 중 유일하게 맞는다는 뜻입니다.
- 판정용 데이터에서는 시뮬레이션을 아직 돌리지 못했습니다. 가장 싼 해결책은 grid arm의 HELMET-200 출력을 생성하는 것입니다.
~~~