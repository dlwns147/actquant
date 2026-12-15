status: ready

# E-0137 report (stage 1 prepared after fix round 4 (exec_4); no full run started)
Code hash (inside experiments/E-0137, `find code -type f | sort | xargs sha256sum | sha256sum`): 3bbe58b70adf0301033a8adefc6fce83a188e44bef897e43c3c4a07c1784a03e. Smoke passed on this code (results/smoke/smoke.md, manifest.md). Launch: `bash experiments/E-0137/code/launch.sh` (after the pre-launch check; stage 1 only), finalize: `bash experiments/E-0137/code/finalize.sh` when all 8 jobs end.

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

- exec_3 (launch_2 fixes; details in results/smoke/smoke.md "Fix round 3"): (1) reference pairs now carry input-ids sha256 (p12 side regenerated, no stored hash), checkpoint hashes and runtime dtypes: 4/4 pairs identical inputs, bf16 both, same checkpoint path; (2) arena records the RESIDENT layout read from the live engine (D93 bits {2:7,4:37,6:95,8:281,16:328,32:20}, G93 {6:3,8:424,16:341}), checked against the frozen plans; analyze137.py exits 8 (no verdict) on a plan-sha / resident-check / 2,048-token calibration / KV-slope failure; (3) finalize.sh full mode exits 10-13 on any artifact failure and writes finalize.done last; 20/20 decision cases pass (5 arena-gate cases, full-mode ok + 3 forced failures).

## Breakdown and outputs
Smoke rows (cap 1024, 2 items x 1 seed): all four rows hit the cap (value 0), so no accuracy breakdown is informative; per-bin table in results/smoke/verdict_record.json (algebra|1013 = 2-4K, precalculus|631 = 12-16K). Reference rows: both items 2-4K, all correct (see smoke.md table). Outputs: results/smoke/outputs.jsonl (smoke + reference rows).

## Calls
- 2026-12-16 · exec_4 · fix round for launch_3 (3 issues). (1) fresh reference: 4 runs on gs15 GPU 7 (~5 min, 0.09 GPU-h; job E-0137-ref137): the unmodified E-0128 p12 worker p12acc.sh (tags REF137D / REF137G appended to E-0128/p12/accjobs.txt, ITEMS=e137_ref2.json, seed 0) and the E-0137 worker rerun (D93ref / G93ref), each wrapped by ref_ident.py pre/post (run-time prompt token-id sha256, checkpoint identity read before and after the run); ref_inputs.py / ref_compare.py bind each side to its own ident file and fail on any inequality. (2) mkarena.py stores the measured components; analyze137.py recomputes arena_2048 and slope, refuses mismatch or slope outside [0.9,1.1] x 6,656; 5 new cases. (3) finalize.sh deletes finalize.done first (exit 14 if not removable); cases o4 / o5. Files changed: experiments/E-0137/code/{ref_ident.py (new), ref137_run.sh (new), ref_inputs.py, ref_compare.py, mkarena.py, analyze137.py, finalize.sh, decision_cases.py, smoke.sh}, results/smoke/*, jobs.jsonl, report.md; outside the folder: gs15 E-0128/p12/accjobs.txt (2 lines appended), gs15 E-0132/{acc12/REF137*, logs12/p12acc_REF137*, refid137/, acc137ref/}.
- 2026-12-16 · exec_1 · froze 240 items (60/bin, no shortfall), wrote analyzer/worker/launch/finalize, smoked (GPU 0, 1; ~0.01 GPU-h), released GPUs · files: experiments/E-0137/{code/*, results/items, results/smoke, jobs.jsonl, report.md}; on gs15 (outside project): /SSD/actquant_rloop/E-0137/{code,items,accjobs*.txt,ka,smoke}, copies of e137_*.json into /SSD/actquant_rloop/E-0132/items/, dirs E-0132/claims137, logs137, acc137 (worker outputs); no project code edited.
- 2026-12-16 · exec_2 · fix round for launch_1 (6 issues) on prereg r3: packed-engine arena measurement (3 arms), gating peak + ledger column + dev-to-held-out errors in the analyzer, same-input reference rows (2 items x 2 arms), finalize.sh as the verdict path, 11 decision cases through finalize.sh, bin labels fixed, re-smoke; GPUs gs15 0,1,2,5,7 released (~0.1 GPU-h) · files changed: experiments/E-0137/{code/analyze137.py, finalize.sh, decision_cases.py, smoke.sh; new code/arena137.py, mkarena.py, ref_compare.py, accjobs_ref.txt; removed code/smoke_check.sh; results/smoke/*; jobs.jsonl; report.md}; on gs15 (outside project, all cleaned): /SSD/actquant_rloop/E-0137/code (pushed copies); no project code outside E-0137 edited.

- 2026-12-16 · exec_3 · fix round for launch_2 (3 issues): ref_inputs.py / mkref2.py / ref_compare.py (input ids hashes, checkpoint, dtypes), arena137.py resident layout + mkarena.py fields + analyze137.py arena gate + code/frozen_plans.json, finalize.sh full-mode failure propagation, decision_cases.py (+9 cases), smoke.sh; re-ran smoke gpu (gs15 0,1,2,5,7, ~0.1 GPU-h, released) + check · files changed: experiments/E-0137/{code/{arena137,mkarena,analyze137,finalize.sh,decision_cases,ref_compare,smoke.sh}, new code/{ref_inputs,mkref2}.py, code/frozen_plans.json, results/smoke/*, jobs.jsonl, report.md}; nothing outside E-0137 except gs15 scratch listed under Cleanup

## 한국어 요약 (fix round exec_2)
- launch_1의 6개 이슈를 모두 처리했습니다. 이슈 1: 패킷 엔진(E-0126)으로 D93 / G93 / K3 세 팔에서 2,048 토큰 요청 1개씩 돌려 arena 바이트(45.76 / 45.75 / 73.92 MB), KV 6,656 B/토큰, 로드된 계획 경로와 sha256(디스크 파일과 일치), 상태 dtype(uint8 코드 + fp16 aux + FP8 PW 큐)과 모든 상주 버퍼를 results/smoke/arena.json에 기록했습니다. analyze137.py는 이 파일로 행별 게이팅 피크(arena + (n_in+n_gen−2048)×KV/토큰)의 팔 평균으로 D ≤ 96 MB, G ≥ D − 3 MB를 판정하고, 실패하면 'unconfirmed (memory)'를 냅니다. ledger 피크는 보고용 열이고, dev→held-out 피크 오차도 verdict_record.json에 기록됩니다.
- 이슈 2: fresh120_p12의 2문항(seed 0, cap 16,384)을 E-0137 워커로 D93 / G93에 다시 돌려 기존 acc12 행과 비교했습니다. 입력 토큰 수, 계획, 상태 바이트, 최종 답, 점수는 같고(4행 모두 정답), 배치가 2행 대 120행이라 토큰 경로와 n_gen은 다릅니다(비트 단위 일치 아님). 이 행들로 finalize 경로의 대조도 실행했고 D−G = 0.0 pt입니다(두 팔 모두 정답인 2문항이라 분산 0이면 규칙상 'defeat'가 나오는 퇴화 표본이며 참고용입니다).
- 이슈 3: finalize.sh가 analyze137.py를 실행해 results/verdict_record.json을 쓰고, decision_cases.py 11개 사례가 모두 finalize.sh를 거쳐 기대한 판정과 종료 코드로 통과했습니다. scripts/score.py는 이 prereg에 predictions 블록이 없어 verdict none이며, verdict_record.json이 판정 기록입니다.
- 이슈 4: launch.sh는 단계 1만 시작합니다(manifest.md에 명시). 단계 2와 보조 팔은 단계 1 이후 별도 실행이며 이번에 새 경로를 추가하지 않았습니다. 이슈 5: 해당 없음. 이슈 6: smoke.md의 구간 표기를 algebra|1013 = 2-4K, precalculus|631 = 12-16K로 바로잡았습니다.
- known-answer 대조는 +4.583 pt(기대 +4.6)로 통과했습니다. 사용 GPU 약 0.1 GPU-h, 모두 반납했습니다. 전체 실행은 시작하지 않았고 PI의 launch check 후 launch.sh를 실행하면 됩니다.

## 한국어 요약 (fix round exec_4, launch_3 수정 3건)
- 이슈 1(참조 비교): gs15 GPU 7에서 수정 없는 E-0128 p12 워커(p12acc.sh, 태그 REF137D/REF137G)와 E-0137 워커(D93ref/G93ref)를 새로 실행(약 5분). 각 실행 직전에 프롬프트 토큰 id sha256과 체크포인트 식별자(config/index sha256, shard 크기·mtime)를 런타임에 기록하고 실행 후 다시 읽어 불변을 확인. ref_compare는 양쪽을 각자의 런타임 해시에 묶고 하나라도 다르면 실패. 결과: 4/4 쌍 입력 해시·체크포인트 동일, 토큰 경로까지 동일(n_gen 1263/1112/1613/1007 양쪽 같음).
- 이슈 2(아레나): arena.json에 측정 성분(slice/scratch/conv/재귀 상태, 2,048·16,384 토큰 KV 바이트)을 저장; analyze137.py가 arena_2048과 기울기를 다시 계산하고, 저장값 불일치 또는 기울기가 6,656 B/token의 [0.9,1.1]배 밖이면 거부(exit 8→finalize 4). 새 케이스 5건(q–u) 모두 의도한 사유로 거부.
- 이슈 3(finalize.done): full 모드가 첫 실패 가능 단계 전에 이전 finalize.done을 삭제하고 삭제를 확인(exit 14). 케이스 o4(아레나 업로드 실패, exit 6), o5(입력 누락, exit 4): 낡은 마커가 있어도 종료 후 마커 없음.
- 결정 케이스 27/27 통과, known-answer +4.583 pt 유지. 코드 해시 3bbe58b70adf0301033a8adefc6fce83a188e44bef897e43c3c4a07c1784a03e.

## 한국어 요약 (fix round exec_3)
- launch_2의 3개 이슈를 처리했습니다. 이슈 1: 기준 쌍(2문항 x D93/G93)마다 입력 토큰 id의 sha256, 체크포인트(경로, config.json / safetensors index / tokenizer 해시, 샤드 크기), 런타임 dtype(bf16)과 vLLM 버전을 양쪽에서 기록·비교합니다. E-0128 p12 쪽은 입력 해시가 저장되어 있지 않아 같은 프롬프트 생성 코드와 토크나이저로 다시 만들어 비교했고(smoke.md에 명시), 4쌍 모두 입력이 같고 dtype과 모델 경로가 같습니다.
- 이슈 2: arena137.py가 계획 파일을 다시 여는 대신 로드된 엔진의 상태 객체(st.lay)와 슬라이스 텐서 모양에서 헤드별 비트 폭과 바이트 수를 읽어 고정 계획과 대조하고, 계획 sha256과 상주 레이아웃 해시를 arena.json에 저장합니다. analyze137.py는 계획 sha256이 고정 계획과 다르거나, 상주 검사 통과 기록이 없거나, 2,048 토큰 보정 / KV 기울기 검사가 실패하면 종료 코드 8로 판정 없이 거부합니다(finalize.sh는 4).
- 이슈 3: finalize.sh 전체 모드에서 원시 행 복사, outputs 생성, outputs 복사가 하나라도 실패하면 종료 코드 10 / 11 / 12로 끝나고 finalize.done은 모든 필수 출력이 있을 때 마지막에만 씁니다. 결정 사례 20개(기존 11 + arena 게이트 5 + 전체 모드 정상 1 + 강제 실패 3)가 모두 통과했습니다.
- known-answer +4.583 pt(기대 +4.6) 그대로 통과. GPU 약 0.1 GPU-h 사용, 모두 반납했습니다. 전체 실행은 시작하지 않았고, PI의 launch check 후 launch.sh를 실행하면 됩니다.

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
exec_4: kept on purpose (cited by smoke.md / ref_compare.json): gs15 E-0132/{acc12/REF137{D,G}_pm.jsonl + pu_, logs12/p12acc_REF137*, refid137/, acc137ref/} and E-0137/{ref137.log, ref_inputs.json, ref_compare.json}; they are deleted when E-0137 closes. Deleted: local code/__pycache__, results/smoke/ref/origin.conf (stray copy of an ssh config from a mistyped scp, removed at once), scratch check.out in the scratchpad; gs15 E-0132/cases137* were recreated by decision_cases.py and are small (<4 MB, same as exec_3, deleted by the next smoke). GPU 7 released.
exec_3: deleted gs15 E-0132/{cases137, cases137full, cases137full_e, fin137, acc137ref, acc137smoke, claims137/acc137*, items/e137_ref2.json} and E-0137/{arena, smoke_*.log, ref_*.json, arena_smoke.json} (all created by this call or the smoke; a few MB), local code/__pycache__, results/smoke/cases/{D,G}_*.jsonl synthetic inputs. Kept: gs15 E-0137/{code (current, same files as local code/), items, accjobs*.txt, jobs137_gs15.jsonl (holds smoke start/end lines; the full run appends)}, results/smoke/ref/acc_*ref.log (evidence).

exec_2 cleanup:
Deleted: gs15 /SSD/actquant_rloop/E-0137/{arena, smoke, ka, smoke_*.log, ref_*.log, ref_compare.json, arena_smoke.json, stray analyze137.py}, E-0132/{cases137 (3.5 MB), acc137ref, acc137smoke, claims137/acc137{ref,smoke}.*, items/e137_ref2.json, logs137/acc_*{ref,sm}.log}, /tmp/triton137a and /tmp/triton137_* in aqrl_main; local results/smoke/cases input jsonl and arena variants, results/smoke/verdict_ka.json (replaced by results/smoke/ka/). Left on purpose: gs15 /SSD/actquant_rloop/E-0137/{code, items, accjobs*.txt, jobs137_gs15.jsonl} and E-0132/items/e137_*.json (needed by launch.sh / finalize.sh); results/smoke/* (cited).
