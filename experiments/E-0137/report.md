status: ready

# E-0137 report (stage 1 prepared after fix round; no full run started)
Code hash (inside experiments/E-0137, `find code -type f | sort | xargs sha256sum | sha256sum`): b89f7f092ba6d8d39485a250f9c0e1f7d5dd0b852870ed18165e4fc5a6e1786a. Smoke passed on this code (results/smoke/smoke.md, manifest.md). Launch: `bash experiments/E-0137/code/launch.sh` (after the pre-launch check; stage 1 only), finalize: `bash experiments/E-0137/code/finalize.sh` when all 8 jobs end.

## Milestones
- [x] code written (code/: make_items, analyze137, e137acc.sh, accjobs*.txt, launch.sh, finalize.sh, outputs137, decision_cases, smoke.sh, arena137, mkarena, ref_compare)
- [x] launch_1 issue 1: packed-engine arena measured per arm (results/smoke/arena.json); analyzer gates on it
- [x] issue 2: same-input reference rows per arm + scored contrast through the production path
- [x] issue 3: finalize.sh runs analyze137.py -> results/verdict_record.json; decision cases (11) run through finalize.sh
- [x] issue 4: launch.sh = stage 1 only, written in manifest.md
- [x] issue 5: nothing to do (Suite line in the prereg)
- [x] issue 6: bin labels fixed in smoke.md
- [x] sanity: known-answer +4.583 pt vs +4.6 expected (PASS, through finalize.sh)
- [ ] full run launched
- [ ] done

## What was measured (facts)
- Arena @2,048-token request (packed engine, K3 g128 KV, RTX PRO 6000): D93 45,759,888 B, G93 45,754,000 B, K3+fp32 73,924,752 B; KV 6,656 B/token (linear 2,048-17,408). Plans loaded by the engine: D93 plan_K3D93.pt sha256 1f55d24c…dd7b, G93 plan_G20.pt sha256 8bfdfe8b…9364 (both equal the files on disk). State store per row: D 20,004,096 B, G 19,998,208 B (codes uint8, aux fp16, PW queue FP8 uint8 + fp32 scales; D has 20 fp32 width-32 heads). Buffer table: results/smoke/arena.json, smoke.md.
- Gating peak on the E-0128 p12 rows (known-answer set): D 89.16 / G 92.75 MB; ledger column 91.28 / 94.88 MB (gating is 2.1 MB below the ledger). Memory gate passes there (D ≤ 96, G ≥ D − 3). Real dev-to-held-out peak errors appear in results/verdict_record.json `dev_to_heldout` after the run.
- Reference rows (2 items x seed 0 x D93/G93, cap 16384): same n_in, plans, state-bytes args, final answers and scores as the p12 rows; all four correct in both; token paths diverge (n_gen 1263/1115, 1112/1069, 1613/1819, 1007/668 new/old) because the batch is 2 rows instead of 120. A same-batch rerun reproduced the earlier 2-row run exactly. Scored contrast on them through finalize.sh: D−G = 0.0 pt.
- Decision cases: 11/11 pass through finalize.sh (accept, defeat, unconfirmed x2, unconfirmed (memory) x2, incomplete x2 with exit 5, missing arm exit 4, ledger-fails-but-gating-passes = accept, known +20 -> +19.9).
- scripts/score.py has no predictions block for this prereg (verdict none, "no predictions block"); results/verdict_record.json written by finalize.sh/analyze137.py is the registered verdict of record.

## Breakdown and outputs
Smoke rows (cap 1024, 2 items x 1 seed): all four rows hit the cap (value 0), so no accuracy breakdown is informative; per-bin table in results/smoke/verdict_record.json (algebra|1013 = 2-4K, precalculus|631 = 12-16K). Reference rows: both items 2-4K, all correct (see smoke.md table). Outputs: results/smoke/outputs.jsonl (smoke + reference rows).

## Calls
- 2026-12-16 · exec_1 · froze 240 items (60/bin, no shortfall), wrote analyzer/worker/launch/finalize, smoked (GPU 0, 1; ~0.01 GPU-h), released GPUs · files: experiments/E-0137/{code/*, results/items, results/smoke, jobs.jsonl, report.md}; on gs15 (outside project): /SSD/actquant_rloop/E-0137/{code,items,accjobs*.txt,ka,smoke}, copies of e137_*.json into /SSD/actquant_rloop/E-0132/items/, dirs E-0132/claims137, logs137, acc137 (worker outputs); no project code edited.
- 2026-12-16 · exec_2 · fix round for launch_1 (6 issues) on prereg r3: packed-engine arena measurement (3 arms), gating peak + ledger column + dev-to-held-out errors in the analyzer, same-input reference rows (2 items x 2 arms), finalize.sh as the verdict path, 11 decision cases through finalize.sh, bin labels fixed, re-smoke; GPUs gs15 0,1,2,5,7 released (~0.1 GPU-h) · files changed: experiments/E-0137/{code/analyze137.py, finalize.sh, decision_cases.py, smoke.sh; new code/arena137.py, mkarena.py, ref_compare.py, accjobs_ref.txt; removed code/smoke_check.sh; results/smoke/*; jobs.jsonl; report.md}; on gs15 (outside project, all cleaned): /SSD/actquant_rloop/E-0137/code (pushed copies); no project code outside E-0137 edited.

## 한국어 요약 (fix round exec_2)
- launch_1의 6개 이슈를 모두 처리했습니다. 이슈 1: 패킷 엔진(E-0126)으로 D93 / G93 / K3 세 팔에서 2,048 토큰 요청 1개씩 돌려 arena 바이트(45.76 / 45.75 / 73.92 MB), KV 6,656 B/토큰, 로드된 계획 경로와 sha256(디스크 파일과 일치), 상태 dtype(uint8 코드 + fp16 aux + FP8 PW 큐)과 모든 상주 버퍼를 results/smoke/arena.json에 기록했습니다. analyze137.py는 이 파일로 행별 게이팅 피크(arena + (n_in+n_gen−2048)×KV/토큰)의 팔 평균으로 D ≤ 96 MB, G ≥ D − 3 MB를 판정하고, 실패하면 'unconfirmed (memory)'를 냅니다. ledger 피크는 보고용 열이고, dev→held-out 피크 오차도 verdict_record.json에 기록됩니다.
- 이슈 2: fresh120_p12의 2문항(seed 0, cap 16,384)을 E-0137 워커로 D93 / G93에 다시 돌려 기존 acc12 행과 비교했습니다. 입력 토큰 수, 계획, 상태 바이트, 최종 답, 점수는 같고(4행 모두 정답), 배치가 2행 대 120행이라 토큰 경로와 n_gen은 다릅니다(비트 단위 일치 아님). 이 행들로 finalize 경로의 대조도 실행했고 D−G = 0.0 pt입니다(두 팔 모두 정답인 2문항이라 분산 0이면 규칙상 'defeat'가 나오는 퇴화 표본이며 참고용입니다).
- 이슈 3: finalize.sh가 analyze137.py를 실행해 results/verdict_record.json을 쓰고, decision_cases.py 11개 사례가 모두 finalize.sh를 거쳐 기대한 판정과 종료 코드로 통과했습니다. scripts/score.py는 이 prereg에 predictions 블록이 없어 verdict none이며, verdict_record.json이 판정 기록입니다.
- 이슈 4: launch.sh는 단계 1만 시작합니다(manifest.md에 명시). 단계 2와 보조 팔은 단계 1 이후 별도 실행이며 이번에 새 경로를 추가하지 않았습니다. 이슈 5: 해당 없음. 이슈 6: smoke.md의 구간 표기를 algebra|1013 = 2-4K, precalculus|631 = 12-16K로 바로잡았습니다.
- known-answer 대조는 +4.583 pt(기대 +4.6)로 통과했습니다. 사용 GPU 약 0.1 GPU-h, 모두 반납했습니다. 전체 실행은 시작하지 않았고 PI의 launch check 후 launch.sh를 실행하면 됩니다.

## Launch plan (for the PI)
Unchanged from exec_1: 8 jobs = {D93,G93} x seeds {0,1 | 2,3} x item halves {a,b} (120 items x 2 seeds each); launch.sh starts one worker per free GPU among 0,1,2,5,7,4 (each < 300 MiB at launch); workers take unclaimed tags (claims137). Stage 1 only. gs15 outputs: /SSD/actquant_rloop/E-0132/acc137/pu_*.jsonl; finalize.sh pulls them and needs results/smoke/arena.json (present).

## Deviations from the prereg
- Seed-pair x item-half split into 8 jobs (all 240 items x 4 seeds per arm still run); batch composition differs from a single 240-item run (token paths may differ; not a registered quantity).
- Item exclusion list = E-0132 items/*.json + E-0136 results ids (p1's counts reproduced); no separate list of "all other dev IDs" was available.
- Arena measured with the packed engine at B = 1, MF 32 (per-row = slice allocation / 32 + scratch / 32 + analytic conv state). Conv state bytes (1,572,864 B, bf16 x len 4) are computed from the conv1d weight shape, not read from a live buffer (the HF conv cache is allocated at join and was not enumerated). The gating accuracy path stays the vLLM fake-quant worker (the prereg's choice).
- The reference rows do not reproduce the p12 token paths (different batch); they match in input tokens, plans, answers and scores.
- Rule edge for the PI: on a zero-variance sample (all D−G = 0) the registered rule gives 'defeat' (upper bound 0 ≤ 0); irrelevant at 240 items x 4 seeds unless D and G tie exactly.

## Problems / what a fix round needs
- scripts/score.py cannot score this prereg (no predictions block); verdict_record.json is the verdict of record per the prereg.
- Per-job runtime for the full run is still unmeasured (estimate in the exec_1 plan: 15-30 min per job).
- Root-owned files created in the container block eco_user from deleting them over ssh; cleanup used `docker exec aqrl_main rm`.

## Cleanup
Deleted: gs15 /SSD/actquant_rloop/E-0137/{arena, smoke, ka, smoke_*.log, ref_*.log, ref_compare.json, arena_smoke.json, stray analyze137.py}, E-0132/{cases137 (3.5 MB), acc137ref, acc137smoke, claims137/acc137{ref,smoke}.*, items/e137_ref2.json, logs137/acc_*{ref,sm}.log}, /tmp/triton137a and /tmp/triton137_* in aqrl_main; local results/smoke/cases input jsonl and arena variants, results/smoke/verdict_ka.json (replaced by results/smoke/ka/). Left on purpose: gs15 /SSD/actquant_rloop/E-0137/{code, items, accjobs*.txt, jobs137_gs15.jsonl} and E-0132/items/e137_*.json (needed by launch.sh / finalize.sh); results/smoke/* (cited).
