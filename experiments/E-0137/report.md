status: ready

# E-0137 report (stage 1 prepared; no full run started)
Code hash (inside experiments/E-0137): 6e2513d533f1d26d704ab5251242bb688400866f1401b3a9b064dff275c28d27. Smoke passed on this code (results/smoke/smoke.md). Launch: `bash experiments/E-0137/code/launch.sh` (after the pre-launch check), finalize: `bash experiments/E-0137/code/finalize.sh` when all 8 jobs end.

## Milestones
- [x] code written (code/make_items.py, analyze137.py, e137acc.sh, accjobs.txt, launch.sh, finalize.sh, outputs137.py, decision_cases.py, smoke.sh, smoke_check.sh)
- [x] sanity test: known-answer +4.583 pt vs +4.6 expected (PASS); 8 decision cases pass
- [x] smoke through the production scorer (2 items x 1 seed per arm, cap 1024; per_unit.jsonl written). scripts/score.py gives verdict none: prereg has no predictions block
- [ ] full run launched
- [ ] done

## Calls
- 2026-12-16 · exec_1 · froze 240 items (60/bin, no shortfall), wrote analyzer/worker/launch/finalize, smoked (GPU 0, 1; ~0.01 GPU-h), released GPUs · files: experiments/E-0137/{code/*, results/items, results/smoke, jobs.jsonl, report.md}; on gs15 (outside project): /SSD/actquant_rloop/E-0137/{code,items,accjobs*.txt,ka,smoke}, copies of e137_*.json into /SSD/actquant_rloop/E-0132/items/, dirs E-0132/claims137, logs137, acc137 (worker outputs); no project code edited.

## 한국어 요약
- 단계 1 준비 완료: 새 MATH 항목 240개(구간당 60, 부족분 없음)를 sorted id + Random(137)로 고정했고 sha256은 results/smoke/manifest.md에 있습니다.
- 워커는 E-0128 p12acc.sh 복사본(e137acc.sh), 분석기는 analyze137.py입니다. E-0128 p12 행으로 known-answer 검사: D−G = +4.58 pt (기대 +4.6) 통과. 결정 사례 8개 모두 통과.
- 스모크(항목 2 x 시드 1, cap 1024)는 두 arm 모두 EXIT 0. 전체 실행은 시작하지 않았으며 launch.sh는 PI의 사전 점검 후 실행합니다.
- 주의: prereg에 predictions 블록이 없어 scripts/score.py는 verdict none을 냅니다. 판정은 analyze137.py가 prereg Decision 줄대로 계산합니다.

## Launch plan (for the PI)
8 jobs = {D93,G93} x seeds {0,1 | 2,3} x item halves {a,b} (120 items x 2 seeds each, same grain as p12). launch.sh starts one worker per free GPU among 0,1,2,5,7,4 (each checked <300 MiB at launch); workers take unclaimed tags (claims137), so with 5 GPUs: two rounds. Expected: p12 jobs of 120 items x 2 seeds (the "fr" MATH jobs, 15 min each, 14 min for D93fr) are not the same size; a 120-item x 2-seed MATH job is expected at roughly 15-30 min per job on one GPU, so 8 jobs on 5 GPUs would end well within 4 h (estimate from E-0128 jobs12_gs15.jsonl, not measured here). GPU 4 held 83 GB at 01:34 (not free), 3 and 6 never. Outputs: gs15 /SSD/actquant_rloop/E-0132/acc137/pu_*.jsonl; end lines in gs15 jobs137_gs15.jsonl.

## Deviations from the prereg
- Seed-pair x item-half split into 8 jobs (the brief's "8 (arm, seed-pair) jobs"); all 240 items x 4 seeds per arm are still run. Batch composition differs from a single 240-item run (gen_ids may differ token-wise; not a registered quantity).
- Item exclusion list = E-0132 items/*.json + E-0136 results ids (p1's counts reproduced); "all other dev IDs" beyond these was not available to me as a list.
- No separate unmodified-reference run (see smoke.md "Reference match").

## Problems / what a fix round needs
- prereg lacks a predictions block: score.py cannot score it (PI decision whether to care).
- The per-job runtime estimate is unmeasured.

## Cleanup
Deleted: results/tmp (copies of E-0132 items), gs15 acc137smoke, claims137/acc137smoke.*, smoke_*.out, /tmp/triton137_* (all tiny). Left on purpose: gs15 /SSD/actquant_rloop/E-0137/{code,items,accjobs*.txt,ka,smoke} and E-0132/items/e137_*.json (needed by launch); results/smoke/* (cited).
