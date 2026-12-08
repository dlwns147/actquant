Status: running           # running | smoke_pending | done | failed | infeasible | blocked
code hash: 2673cd6d765bd0b07d13195456006effeab3ebd74a0105ae9a0ffba5650d4391 (smoked on this code, 12-09, exec_8)
launch: `bash experiments/E-0038/code/launch.sh <one free gs15 GPU id>` (from the project root). It runs one job, E-0038-full-tf5:
objective (about 70 min, about 80 GB host RAM) -> lock -> verdict stage (HELMET copy) -> finalize -> score.py. Nothing needs moving
aside: results/obj_tf5/objective.jsonl and results/lock_tf5/ do not exist yet.

# Report E-0038

## Fix round 4 (12-09, exec_8; launch_2.md ok_to_launch false): smokes passed, ready for the pre-launch check
1. **HELMET on gs15.** I copied the prereg's source, /home1/leesangjun/SJ/HELMET (login node, `ssh ai_cluster_23`), as one tar stream to
   `/SSD/actquant_rloop/E-0038/HELMET` (1.3 GB, not on /NAS). The copy holds data.py, utils.py, arguments.py, model_utils.py, eval.py,
   scripts/, prompts/, configs/, pydeps/ and the six tasks' 16K files: json_kv test_k220; kilt nq / triviaqa / hotpotqa dev k105 plus
   train k3 demos; hf_offline banking77 and clinic150.
   - New `code/score2_helmet.py` runs the unchanged `tests/rloop/e0013_score2.py` with `utils.helmet.HELMET_DIR` set to the copy
     (env E0038_HELMET_DIR). The tf5 tree's helmet.py is not edited.
   - Three environment gaps came up in the smokes, each fixed in the wrapper or run_verdict.sh:
     - HELMET's vendored pytrec_eval is cp311 and gs15 has python 3.12. A cp312 build (pytrec_eval-terrier 0.5.11, 1.1 MB) is in
       /SSD/actquant_rloop/E-0038/pydeps312 and goes on PYTHONPATH. pytrec_eval is used only by msmarco.
     - The scorer's LlamaEvaluator init loads `chat:gov_report`, which is not cached on gs15 (HF offline). The wrapper passes empty
       evaluator loaders, as objective_tf5.py does. Those loaders feed only the evaluator's loss/ppl and the FP-teacher logits it
       stores at init; e0013_score2.py never reads them, and generation is greedy.
     - Hub kernels are off (USE_HUB_KERNELS=0, as in the objective).
   - `run_verdict.sh` checks every needed HELMET file before any generation. A missing file gives rc 3, VERDICT_BLOCKED.
   - **Smoke E-0038-smoke-verdict-tf5-r3** (GPU 5, rc 0): the distinct lock dep2 vs matv2_5 reached generation for both arms,
     1 item × 6 tasks × 2 configs. All 6 prompts were the same for both arms and equal to the 12-04 panel prompt (input_sha256).
     The dep2 texts on gs15 equal the A100 / tf4.51 texts on all 6 items. The top-1 margins differ by ≤ 0.375. Table in smoke.md §B.
2. **Complete-window objective** (`code/objective_tf5.py`). Each window now scores all 16,383 valid next-token positions, not the
   last 512.
   - Student: the reference's scored block runs at every 512-token offset. For each prefix Pn = 512 … 15,872, one prefill of
     x[:Pn] goes through the KIVI cache and the next 512 tokens go through that cache. Block 0 covers positions 0–510 with no
     prefix. So each position reads a cache built by one prefill of everything before its block, as a benchmark prompt does.
   - The last block is exactly the reference's. Under the old formula it reproduces the exec_7 record bit for bit (diff 0.0 on
     both smoke windows).
   - Teacher: ev.model before any `ev.sample`, full length, bf16, held in CPU RAM (about 80 GB for 16 windows).
   - Why not a deep-copied teacher: it is changed by `ev.sample` (diagnostic E-0038-diag-last512: max |Δlogit| 23.9 after
     sampling). My first try (smoke r5) used it, and that showed up as a wrong last-512.
   - Why not a running 512-chunk cache (smoke r4): it builds ThinK masks and quant groups differently from a single prefill, so
     I dropped it.
   - `lock_tf5.py` now accepts only complete-window records on all 16 windows. Old last-512 records are refused (known answer D).
   - Cost: 21.5 s per window, about 70 min for the 12 endpoints. GPU peak 42 GiB.
   - **Deviation:** the 12-04 L40S lock records (results/objective/, results/lock/) and the exec_6/7 gs15 smoke values used only
     the last 512 positions. They do not match the registered objective. Both arms are re-measured anyway.
   - Smoke dep7, windows 1–2: complete-window JSD 0.02833 / 0.09639; last-512 0.00612 / 0.10464.
3. **jsd_tok.** It now computes log m = logaddexp(log q, log p) − log 2 from the log-probabilities, with no 1e-7 floor.
   - Identical distributions give 2.9e-8 (float32 rounding; asserted < 1e-6 in every run).
   - The floor mattered: on dep7 window 1's last block, the old formula gives 0.104165 and the new one 0.104642.
- Also fixed: the launch's `submitted` pid. `$!` was the setsid fork (smoke r4 logged 16542; the job was 16544). launch.sh now
  records the job bash's own pid, which it writes to `<log>.pid`.
- Smokes (all on hash 2673cd6d…, details `results/smoke/smoke.md` "Fix round 4"):
  - objective E-0038-smoke-obj-tf5-r7 (rc 0): 6 checks + lock known answers A–D, all pass.
  - verdict E-0038-smoke-verdict-tf5-r3 (rc 0): pass.
  - finalize-path smoke: 7/7 pass. score.py on results/smoke gives kill, values 0/0, problems []. The known-answer contrast of
    +50 pp gives bounds [0, 100] and verdict hold.
- Expected full-run cost on 1 GPU:
  - objective about 1.2 GPU-h;
  - verdict (unless the lock is identical-dep2): 221 × 6 × 2 configs, about 1.5–2.5 GPU-h.
  - Total about 3–4 GPU-h. Spent so far is about 5 GPU-h of the 12 GPU-h ceiling.
- Breakdown and outputs: no full-run outputs yet (not launched, as the brief says). The smoke's 6 paired items are in smoke.md §B.

## Fix round 3 (12-09, exec_7; launch_1.md ok_to_launch false) — smokes passed, ready for the pre-launch check
1. **Scored values = the registered bounds.** `code/analyze.py` now writes the decision rows `macro_delta_lower_pp` /
   `macro_delta_upper_pp` as 6 units each (one per task): task t's mean in the bootstrap replicate at the 5th / 95th
   percentile of the equal-weight six-task mean of (dependency - matched) (paired, task-stratified cluster resampling, B 10,000,
   seed 118). Their mean is exactly the registered bound (asserted to 1e-9), so `scripts/score.py` (unchanged) reads the
   bounds. One aggregate unit would not do: score.py flags a single-unit row in the full run as a problem. The per-task values
   are components of one replicate, not per-task bounds (those are in analysis/bounds.json `per_task`). Per-item paired
   deltas moved to the non-decision metric `item_delta_pp`; `accuracy_pct` per arm is unchanged. Known-answer contrast through
   score.py: +50 pp, bounds [0, 100] -> win value 0, kill value 100, verdict hold (expected hold). Pass.
2. **Full path in launch.sh.** One detached job `E-0038-full-tf5`: `objective_tf5.py` (12 endpoints) -> `lock_tf5.py` ->
   `run_verdict.sh` (rewritten; reads `results/lock_tf5/{lock,cfgs}.json`) -> `finalize.sh` -> score.py -> verdict.json.
   run_verdict.sh modes:
   - `reuse_identical`: identical picks of the 12-04 arch hash (dep2): the verified 1,326 outputs in results/verdict are reused.
     Smoked end-to-end on the full 1,326 real outputs: kill, bounds [0, 0].
   - `scored_gs15` (any other lock: distinct picks, or an identical new pick): every config in cfgs.json is scored with the
     unchanged `tests/rloop/e0013_score2.py` (tf5 tree) on the frozen panel, 221 x 6, into `results/verdict_tf5/<task>/`.
     The run resumes per task with a done marker keyed to the cfgs.json sha256. Both arms are scored on gs15: the 12-04 A100 /
     tf4.51 dep2 outputs are not paired with gs15 outputs, because the objective smoke showed a platform shift (+2.24e-4 JSD).
     This is my reading of "reuse verified matching outputs" (same config and same platform); the PI may decide otherwise.
   - `blocked` (rc 3, `results/verdict_tf5/blocked.json`, no finalize.done): the precondition for scored_gs15 failed.
   - **Open blocker for scored_gs15:** HELMET (code, configs and test/demo data, `utils/helmet.py HELMET_DIR=/NAS/SJ/HELMET`)
     is absent on gs15, so a lock other than identical-dep2 ends with rc 3 VERDICT_BLOCKED (smoked). `e0013_score2.py` has not
     run on the tf5 stack (no HELMET to smoke it with). To unblock: restore HELMET at /NAS/SJ/HELMET (or point HELMET_DIR at a
     copy), then smoke one item of e0013_score2.py on tf5 before the verdict stage runs.
   - Panel: `results/panel/panel_items.jsonl` is a truncated restore (written 12-09 21:56 by another process, 599 complete
     lines of 1,326, not touched). The new `code/rebuild_panel.py` rebuilds the panel with the registered merge from the
     complete 12-04 `part_<task>.jsonl` files (221 each). The rebuild is byte-equal to the restored prefix, and all 1,326
     prompt hashes equal the existing outputs' input_sha256. It goes to /SSD/actquant_rloop/E-0038/panel_rebuilt (outside the
     project root, 107 MB). analyze.py also asserts that both arms saw the same prompt (input_sha256) for every item.
   - finalize.sh checks that the provenance arch hashes equal the lock's (smoked: a mismatch fails, with no finalize.done).
3. **pipefail.** finalize.sh has `set -euo pipefail` and no pipe around the analyzer. An analyzer failure exits rc 4 before
   finalize.done and score.py (smoked: a missing matched task gives rc 4 and neither file).
- Smokes (details `results/smoke/smoke.md`): GPU objective smoke E-0038-smoke-obj-tf5-r3 (gs15 GPU 5, pid 7540, rc 0, 82 s):
  dep7 0.03392798430286348 twice, equal to exec_6; lock known answers pass. CPU path smoke: 7/7 checks pass.
- Expected full-run cost: objective about 6 min (~0.1 GPU-h). Verdict stage: none if the lock is identical-dep2, otherwise
  blocked on HELMET. Once HELMET is back, about 12 task-config runs at ~0.3 GPU-h each, about 3.6 GPU-h, on one GPU.

## gs15 / tf5 port (12-09, D-040/D-041) — smoke passed, ready for the pre-launch check
- **Deviation (tf5 port):** Slurm is in maintenance, so the remaining step (the objective + lock of fix round 2) runs on gs15
  (RTX PRO 6000 Blackwell, torch 2.11 cu128, transformers 5.26, sdpa) through `code/objective_tf5.py` (same objective as
  `t13_dependency_poc.py phase_objective`: 16 eval windows, last 512 tokens, token-mean JSD vs unquantized teacher; KIVI+ThinK fake
  quant, packing off). The prereg's L40S / transformers-4.51.3 stack is not used for this step.
- **Smoke E-0038-smoke-obj-tf5** (pid 5005, GPU 7, rc 0, 82 s): dep7 evaluated twice on gs15 = 0.03392798430286348 both times
  (repeat-forward exact), vs the 12-04 L40S record 0.03370386 (+2.24e-4; outside the 1e-5 cross-platform tolerance). Hence
  **both arms are re-measured on gs15**: all 12 rank_v2 endpoints (incumbent, dep0-7, matv2_1, matv2_5, matv2_7), and
  `code/lock_tf5.py` locks from gs15 records only (the 12-04 L40S records in results/objective/ are not mixed in).
  Lock known answers (planted records A/B/C: non-identical, identical, HOLD) all pass.
- **Finalize-path smoke** (`code/smoke_finalize_tf5.sh`, 2 real json_kv items): identical path -> macro 0, bounds [0, 0];
  `score.py --results results/smoke`: verdict kill, problems [], win row 0.0 not met, kill row 0.0 met.
  Known-answer contrast (planted matched miss on 1 of 2 items): expected +50 pp, bounds [0, 100]; actual 50.0, [0.0, 100.0]. Pass.
  Details in `results/smoke/smoke.md`.
- **Lost input, smallest fix:** `results/panel/` (panel_items.jsonl, panel.json, prompt_sha256.json) is missing after the 12-09
  /NAS deletion and was never committed. `code/analyze.py --panel_from_verdict` takes the item list from the dependency arm's
  verdict outputs and asserts 221 distinct clusters per task x 6 = 1,326 (no completeness check against the frozen panel file
  any more). With the 12-04 lock it reproduces the 12-07 per_unit.jsonl exactly (sorted, byte-identical).
- **Full run (`code/launch.sh <gpu>`):** one detached job `E-0038-obj-tf5` on 1 gs15 GPU: objective on the 12 endpoints ->
  `results/obj_tf5/objective.jsonl`, then `lock_tf5.py` -> `results/lock_tf5/{lock,cfgs}.json`. Expected ~12 x 22 s + 21 s
  teacher + ~15 s load = about 5-6 min, ~0.1 GPU-h.
- **`code/finalize.sh`:** uses the existing 6 x 221 verdict outputs (scored 12-04/12-07 on A100 for the 12-04 dependency pick dep2,
  arch 00658932...) ONLY if the gs15 lock has identical picks AND that pick is the same arch hash; then analyze -> per_unit.jsonl,
  outputs.jsonl, metrics.json, bounds, finalize.done, score.py -> verdict.json. Otherwise it exits rc 2 `VERDICT_NEEDED`
  without finalize.done. **Known blocker for that branch:** the verdict scorer (`e0013_score2.py`) needs HELMET data
  (`utils/helmet.py HELMET_DIR=/NAS/SJ/HELMET`) and it is absent on gs15 (`/NAS/SJ/HELMET` and `/home1/leesangjun/SJ/HELMET`
  missing), so a new pick could not be verdict-scored here until HELMET is restored.
- Old Slurm smokes: E-0038-smoke-obj-v2b and -v3 already carry "abandoned" end lines; every run in jobs.jsonl has an end line.

## Fix round 2 (audit_1, class D: matched-arm score exchange across swap signatures) — in progress
- Defect (audit_1): in the 12-04 rank step the stratum held only old weight bits / old cache bits, and each edge's endpoint
  was chosen after the permutation, so matched-arm edge 954 (w 2->4, cache (2,128,64)->(2,128,0)) received edge 956's score
  0.259765625 (w 2->3, cache (2,128,0)->(3,128,0)). The 12-04 matched picks and lock are therefore invalid; the kill verdict
  of 18:01 is withdrawn pending the rerank.
- Fix: `code/rerank_v2.py` (new; reference `tests/rloop/t13_dependency_poc.py` not edited): canonical endpoint per edge
  fixed before permutation; stratum = (src role, receiver, sep bin, src band, receiver band, w_old, w_new, full kv_old,
  full kv_new); seed-118 permutation over results/trace/; asserts every score exchange stays inside one full signature.
- Rerank job: E-0038-rerank-v2 (slurm 1749861, CPU, rc 0). Re-run inside E-0038-smoke-obj-v2 with a naming fix (same picks).
- Rerank result (`results/rank_v2/rank.json`, seed 118): strata 229 (v1) -> 814 (v2), 466 singleton strata, 817 of 1,914
  edges are permutation fixed points; 1,914 distinct canonical endpoints; every score exchange stays inside one full
  signature (asserted); all 16 picks byte-equal (6,182,513,760), role counts equal, under cap, edit distance 4, no archive hit.
  | rank | dependency (unchanged) | matched v2: edge <- score source edge, score | objective record |
  |---|---|---|---|
  | 0 | dep0 (e1546, 0.28723) | dep0 e1546 <- e1546 (fixed point) | yes 0.03294 |
  | 1 | dep1 (e1547, 0.26477) | **matv2_1** e1707 (down_proj s4->8, v t7->23) <- e1547 | **no** |
  | 2 | dep2 (e954, 0.26074) | dep2 e954 <- e954 (fixed point) | yes **0.03158** |
  | 3 | dep3 (e956, 0.25977) | dep3 e956 <- e956 | yes 0.03449 |
  | 4 | dep4 (e955, 0.25757) | dep4 e955 <- e955 | yes 0.03451 |
  | 5 | dep5 (e899, 0.25684) | **matv2_5** e1009 (up_proj s2->15, v t3->16) <- e899 | **no** |
  | 6 | dep6 (e922, 0.25610) | dep6 e922 <- e922 | yes 0.03242 |
  | 7 | dep7 (e310, 0.25610) | **matv2_7** e510 (gate_proj s6->16, v t7->26) <- e310 | **no** |
  - Dependency arm: identical to 12-04 (`dependency_picks_unchanged: true`), lock pick dep2 stands.
  - Matched arm v2 shares 5 of 8 endpoints with the dependency arm (v1 shared 4), including dep2 (the dependency pick, which
    in v2 keeps its OWN measured score as a fixed point of a stratum). 3 endpoints need the objective: matv2_1, matv2_5, matv2_7.
    The picks differ only if one of them scores JSD < 0.031585 (dep2); otherwise both arms lock dep2 again.
- Smoke (rule 7): first attempt E-0038-smoke-obj-v2 (slurm 1749970, L40S n85) died in the objective phase with
  `CUDA error: uncorrectable ECC error` (hardware on n85). Resubmitted as E-0038-smoke-obj-v2b (slurm 1749974, --exclude=n85):
  re-evaluates dep7 (expected 0.03370386, tol 1e-5). PENDING at the end of this call. Details `results/smoke/smoke.md`.
  v2b was purged unstarted in the cluster maintenance (end line "abandoned"); resubmitted 12-08 as E-0038-smoke-obj-v3
  (slurm 1750571, L40S, --exclude=n85), same command, same wrap (diff = run_id only), code hash 79d5cdb9… unchanged.
- **Next call (after the smoke passes)**, all with existing code (`code/launch.sh`, code hash 79d5cdb9…):
  1. `EXCL=--exclude=n85 bash code/launch.sh E-0038-obj-v2 l40s 1 "bash /home1/leesangjun/sbatch/actquant/cpu_job.sh \"pip install -q --no-deps <2 wheels> && python3 -u tests/rloop/t13_dependency_poc.py --cap 5.762 --seed 118 --phase objective --res /NAS/SJ/actquant/rloop/experiments/E-0038/results/obj_v2 && python3 -u /NAS/SJ/actquant/rloop/experiments/E-0038/code/rerank_v2.py --phase lock --seed 118 --res /NAS/SJ/actquant/rloop/experiments/E-0038/results\""`
     (3 endpoints, ~2 min objective + model load; writes `results/obj_v2/objective/objective.jsonl`, `results/lock_v2/{lock,cfgs}.json`;
     old `results/lock/` kept).
  2. If `lock_v2.identical_picks`: re-run `code/finalize.sh` + score.py, status done. Otherwise: new verdict wrapper for
     the matched pick (cfg from lock_v2/cfgs.json), smoke one item, 6 A100 jobs × 221, extend finalize to the paired contrast.
- GPU-h so far: 3.66 (engine) + 12-07 verdict reruns and smoke (stamps in jobs.jsonl) + rerank (CPU, 0) + smoke-obj-v2
  (died; ~0.03 GPU-h before the error). Remaining full-run need for step 1: ~0.1 GPU-h; within the 12 GPU-h ceiling.

Full run launched 2026-12-07 (all PENDING/Priority in the A100-80GB queue at the check):
| run_id | slurm | task | supersedes |
|---|---|---|---|
| E-0038-verdict-json_kv | 1749615 | json_kv | E-0038-20261204-185129_de53b2_cpu_job |
| E-0038-verdict-kilt_triviaqa | 1749616 | kilt_triviaqa | E-0038-20261204-185129_630ae8_cpu_job |
| E-0038-verdict-kilt_hotpotqa | 1749617 | kilt_hotpotqa | E-0038-20261204-185129_421134_cpu_job |
| E-0038-verdict-icl_clinic150 | 1749618 | icl_clinic150 | E-0038-20261204-185129_d2dca2_cpu_job |

Logs: `results/logs/<run_id>.log`. Each job writes its end line to jobs.jsonl. When all four are done: `bash code/finalize.sh`
(fails without finalize.done if any of the 1,326 items is missing) → per_unit.jsonl, outputs.jsonl, metrics.json, bounds.json,
finalize.done, verdict.json.

## Milestones
- [x] code written: `code/run_verdict.sh` (fixed verdict wrapper), `code/analyze.py` (analyze phase, scorer format),
      `code/finalize.sh`. Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`): `fe6efaac0d4cbc0f…`
- [x] sanity test (engine smoke 12-04, `results/smoke/smoke.json`): plant test max error 7.8e-16 (expected 0, tol 1e-6),
      identity patch margin change 0.0 (expected 0), repeat-forward noise 0.0, byte / role-count equality of a matched pair: equal.
- [x] smoke through the production scorer: E-0038-smoke-verdict1 (slurm 1749352): 1 json_kv item through `e0013_score2.py`
      with the fix, then `analyze.py --partial`. rc 0, 1,867 s wall (START 1796629368 / EXIT 1796631235). The item was correct
      for both arms, 100 gen tokens, first-token margin 13.375. `score.py --results results/smoke`: problems [], lock_ok true,
      win row value 0.0 (not met), kill row value 0.0 (met). Code hash `fe6efaac0d4cbc0f79f523fa4cc29b75b3be4f828cdfb306a968c6108d9bc1d0`
      (unchanged at launch). Details in `results/smoke/smoke.md`.
- [x] full run launched: 4 A100-80GB jobs, 221 items each (slurm 1749615-1749618), see the table above.
- [ ] done

## Facts carried over from the engine run (exec_report.md, 12-04)
- Incumbent: s0le `archs.csv` row 6, 6,182,513,760 bytes (cap 5.762 GiB = 6,186,900,389 bytes).
- Menu: 1,914 edges (source roles o/gate/up/down_proj → K/V input of a later layer); all 1,914 traced in 8 L40S shards.
- Objective (16 windows, token-mean JSD), `results/lock/lock.json` (locked 12-04 09:48 UTC, `verdict_labels_read_before_lock: false`):
  | arm | candidates (JSD) | pick |
  |---|---|---|
  | dependency | incumbent 0.03330, dep0 0.03294, dep1 0.03381, dep2 **0.03158**, dep3 0.03449, dep4 0.03451, dep5 0.03507, dep6 0.03242, dep7 0.03370 | dep2 |
  | matched | incumbent 0.03330, mat0 0.03356, mat1 0.03375, dep3 0.03449, dep2 **0.03158**, dep4 0.03451, mat5 0.03262, dep6 0.03242, mat7 0.03317 | dep2 |
  - The matched arm's menu shares 4 of 8 endpoints with the dependency arm (dep2, dep3, dep4, dep6), and the
    shared endpoint dep2 has the lowest JSD in both arms, so **`identical_picks: true`**: both arms locked arch hash
    `00658932…059467`. By the prereg ("Valid identical picks give an exact zero contrast"), the primary contrast
    is exactly 0 with bounds [0, 0]. When finalized, the win row (lower > 2) is not met and the kill row (upper < 2) is met.
- Verdict (step 4, 12-04 18:51, A100-80GB): one config (`dependency_pick` = dep2) on 221 fresh clusters × 6 tasks
  (1,326 panel items). icl_banking77 (0c5106) and kilt_nq (64eb1a): 221/221 items done. The other four (json_kv
  de53b2, kilt_triviaqa 630ae8, kilt_hotpotqa 421134, icl_clinic150 d2dca2) ended with rc 1 and no output. Step 5
  (analyze, 5aeaca) failed: `884 panel items without output` (= 4 × 221).

## Diagnosis of the four failed verdict jobs
All four logs fail the same way, inside `LlamaEvaluator.__init__` → `get_loader('chat:gov_report')` → `get_gov_report`.
`datasets` printed `The repository for launch/gov_report contains custom code … Do you wish to run the custom code? [y/N]`,
fell back to the cached dataset, and left its 15 s trust_remote_code SIGALRM armed. The alarm then fired during
tokenization: `ValueError: Loading this dataset requires you to execute custom code … trust_remote_code=True`
(`datasets/load.py _raise_timeout_error`). The two successful jobs printed no prompt (`[chat] 'chat:gov_report': no
test-side loader …`). Whether the prompt appears depends on the node (seen on n77). This is an environment race, not
a code or input defect. Every registered input exists.
**Fix:** `code/run_verdict.sh` exports `HF_DATASETS_TRUST_REMOTE_CODE=1` in the container command, so the prompt and
its alarm never happen. `tests/rloop/e0013_score2.py` is unchanged. No file outside the experiment folder was changed.

## Planned full run (after the smoke passes)
Four A100-80GB jobs, one per missing task, 221 items each, output to `results/verdict/<task>/`:
`E-0038-verdict-json_kv` (supersedes …_de53b2), `-kilt_triviaqa` (…_630ae8), `-kilt_hotpotqa` (…_421134),
`-icl_clinic150` (…_d2dca2). Then `code/finalize.sh` → `results/per_unit.jsonl`, `outputs.jsonl`, `metrics.json`,
`analysis/bounds.json`, `finalize.done`, `verdict.json`.

## Budget
GPU-h spent by the engine runs (sum of `gpu_h` in jobs.jsonl): **3.66** of 12. The four reruns are about 0.28–0.35
GPU-h each (from the two successful verdict jobs), so about 1.4 GPU-h. The smoke adds about 0.1. Projected total ≈ 5.2 GPU-h.

## Calls
- 2026-12-07 · fix round: diagnosed the 4 failed verdict jobs (datasets trust_remote_code alarm); wrote fix wrapper,
  analyze and finalize; submitted the one-item smoke E-0038-smoke-verdict1 (slurm 1749352). Files: `report.md`,
  `jobs.jsonl` (appended), `code/run_verdict.sh`, `code/analyze.py`, `code/finalize.sh`, `results/smoke/wrap_cmd.txt`,
  `results/logs/` (new). Nothing outside `experiments/E-0038/`.

- 2026-12-07 · post-smoke: recorded the smoke pass, launched the four verdict jobs (1749615-1749618) with `supersedes`.
  Files: `report.md`, `jobs.jsonl` (appended), `results/smoke/smoke.md` (new), `results/launch/launch_full.sh` (new; kept out of
  `code/` so the smoked code hash stays the same), `results/logs/E-0038-verdict-*.wrap.txt` (new). Nothing outside `experiments/E-0038/`.
- 2026-12-07 · fix round 2 (audit_1 class D): wrote `code/rerank_v2.py` (canonical endpoint before permutation, full
  old/new option signature in the stratum, rank + lock phases) and `code/launch.sh`; reranked with seed 118 (rank_v2:
  dependency unchanged, matched has 3 endpoints without objective records); objective smoke hit an ECC error on n85, resubmitted
  (1749974, pending) -> status smoke_pending. Files: `report.md`, `jobs.jsonl` (appended), `code/rerank_v2.py`, `code/launch.sh`,
  `results/rank_v2/*`, `results/obj_v2/rank/endpoints.json` (+ menu symlink), `results/smoke/obj_v2/rank/endpoints.json`
  (+ menu symlink), `results/smoke/smoke.md` (appended), `results/logs/E-0038-{rerank-v2,smoke-obj-v2,smoke-obj-v2b}.*`.
  Nothing outside `experiments/E-0038/`. Old `results/rank/` and `results/lock/` untouched.
- 2026-12-08 · resubmit only: E-0038-smoke-obj-v3 (slurm 1750571, L40S, supersedes v2b) with the identical command; launch line
  written by hand (to carry "supersedes"; `code/` unchanged, hash 79d5cdb9…). Files: `report.md`, `jobs.jsonl` (appended 2 lines),
  `results/logs/E-0038-smoke-obj-v3.wrap.txt` (new). Nothing outside `experiments/E-0038/`. Cleanup: nothing temporary created.

- 2026-12-09 · tf5 port continue (exec_6): checked the killed call's gs15 objective smoke (rc 0) and lock known answers; fixed
  the /NAS paths in code/{objective_tf5.py,lock_tf5.py,known_answer_lock.py,smoke_tf5.sh}; analyze.py gained `--lock` and
  `--panel_from_verdict`; rewrote code/launch.sh (gs15 local, detached) and code/finalize.sh (gs15 lock, VERDICT_NEEDED guard);
  new code/smoke_finalize_tf5.sh; ran the finalize-path smoke + score.py -> status ready. Files: `report.md`, `code/*` as listed,
  `results/smoke/{smoke.md (appended), per_unit.jsonl, metrics.json, outputs.jsonl, analysis/, ka/, tf5_verdict/, smoke_finalize_tf5.log,
  score_tf5.txt}`, `results/smoke/v1_1207/` (12-07 smoke outputs moved there). Nothing outside `experiments/E-0038/`.
  Cleanup: a scratch analyze output (1,326-item check) in the session scratchpad deleted; nothing else temporary created;
  `/SSD/actquant_rloop/E-0038/search_tf5` (killed call's tf5 tree with the AWQ-table link, 488 MB) kept on purpose: launch.sh uses it.

- 2026-12-09 · fix round 3 (exec_7, launch_1.md): analyze.py decision rows -> bound components (score.py reads the registered
  bounds), --panel, prompt-pairing assert; rewrote code/run_verdict.sh (gs15, lock_tf5/cfgs.json, reuse / scored / blocked);
  new code/rebuild_panel.py; rewrote code/finalize.sh (pipefail, provenance check, rc 4 on analyzer failure) and code/launch.sh
  (objective -> lock -> verdict -> finalize); extended code/smoke_finalize_tf5.sh (7 checks); ran the GPU smoke
  E-0038-smoke-obj-tf5-r3 (GPU 5) and the CPU path smoke -> status ready, hash 6f26b20f…. Files: `report.md`, `jobs.jsonl`
  (appended 3 lines), `code/{analyze.py,run_verdict.sh,rebuild_panel.py,finalize.sh,launch.sh,smoke_finalize_tf5.sh}`,
  `results/smoke/{smoke.md (appended), per_unit.jsonl, metrics.json, outputs.jsonl, analysis/, score_tf5.txt, ka/, tf5_verdict/,
  fin_reuse/, fin_block/, fin_dist/, fin_hash/, fin_pipe/, obj_tf5/ (rewritten), smoke_finalize_tf5.log}`,
  `results/logs/E-0038-smoke-obj-tf5-r3.log`. Nothing outside `experiments/E-0038/` except the temporary
  /SSD/actquant_rloop/E-0038/panel_rebuilt (deleted).

- 2026-12-09 · fix round 4 (exec_8, launch_2.md): copied HELMET (code + six tasks' 16K data) to /SSD/actquant_rloop/E-0038/HELMET plus a
  cp312 pytrec_eval to /SSD/actquant_rloop/E-0038/pydeps312. Made the objective complete-window (per-block single prefill, teacher in RAM).
  jsd_tok now uses logaddexp. Fixed the pid recording. Ran these smokes on GPU 5: obj r4 (killed), r5 (failed), diag-last512, r6 (failed
  on tolerance), r7 (pass); verdict -tf5, -r2 (failed on env), -r3 (pass); finalize path 7/7. Status ready, hash 2673cd6d….
  Files: `report.md`; `jobs.jsonl` (appended); `code/{objective_tf5.py, lock_tf5.py, known_answer_lock.py, smoke_tf5.sh, run_verdict.sh,
  launch.sh, smoke_finalize_tf5.sh}` (changed); `code/{score2_helmet.py, smoke_verdict_tf5.sh, diag_last512.py}` (new);
  `results/smoke/{smoke.md (appended), obj_tf5/, obj_tf5_r3/ (exec_7 record moved), verdict_tf5/, verdict_tf5_check.json,
  diag_last512.json, smoke_finalize_tf5.log, score_tf5.txt, per_unit.jsonl, metrics.json, outputs.jsonl, ka/, fin_*/}`;
  `results/logs/E-0038-{smoke-obj-tf5-r4..r7, diag-last512, smoke-verdict-tf5, -r2, -r3}.log`. Outside the project:
  /SSD/actquant_rloop/E-0038/{HELMET, pydeps312} (new). Nothing else outside `experiments/E-0038/`.

## Breakdown and outputs
Pending (needs all six tasks). For the two finished tasks, `results/verdict/{kilt_nq,icl_banking77}/dependency_pick.jsonl` hold
221 items each, with output, gen_ids and first-token top-20 logits.

## Deviations from the prereg
- Carried over from the engine: source roles are o/gate/up/down_proj only (q/k/v sources not traced, both arms same
  menu). Each arm takes its top 8 edges with distinct endpoints.
- (Superseded 12-09, fix round 3.) Before exec_7 the decision rows carried per-item deltas, so score.py read the mean delta and
  not the bounds. Now they carry the per-task components of the bound replicates, and score.py's value equals the registered
  bound for identical and for distinct picks.
- Verdict platform for new picks: gs15 RTX PRO 6000 / tf5, both arms (not A100 / tf4.51.3 as registered). It is blocked until
  HELMET is restored.
- Frozen panel: rebuilt from the 12-04 parts with the registered merge, because the restored panel_items.jsonl is truncated.
- (Fix round 4.) The objective scores all 16,383 positions of each of the 16 windows, as registered. The 12-04 lock records and the
  reference phase_objective used the last 512 only. Neither is used by the gs15 lock.
- (Fix round 4.) The verdict scorer runs through code/score2_helmet.py on a gs15 copy of HELMET. It uses empty evaluator loaders
  (gov_report is not cached; the scorer never reads them), hub kernels off, and a cp312 pytrec_eval build.

## Problems / what a fix round needs
- None open. Next: once the four end lines are in jobs.jsonl, run `code/finalize.sh` (stdlib only; run it as a CPU Slurm job per site rules).
- 2026-12-07 18:01 (PI): finalize.sh rc 0, score.py -> kill (macro_delta_upper_pp 0.0 < 2: met; identical picks), n = 1,326 paired items.
  Withdrawn by audit_1 (matched-arm stratum defect); see "Fix round 2" at the top.

## Cleanup (12-09, exec_6)
- Deleted: scratch analyze output of the 1,326-item check (session scratchpad, ~3 MB).
- Kept on purpose: `/SSD/actquant_rloop/E-0038/search_tf5` (488 MB; tf5 tree + AWQ-table link used by objective_tf5.py / launch.sh);
  `results/smoke/{tf5_verdict,ka}/` (2-item inputs of the cited finalize smoke); `results/smoke/v1_1207/` (12-07 smoke cited in smoke.md).
- No background process started; no GPU used in this call.

## Cleanup (12-09, exec_8)
- Deleted:
  - /SSD/actquant_rloop/E-0038/panel_rebuilt (107 MB; the verdict smoke rebuilt it, and launch rebuilds it);
  - results/smoke/fin_{dist,hash,pipe}/verdict_tf5 (planted copies, ~9 MB) and results/smoke/fin_{dist,reuse}/outputs.jsonl (~6 MB);
  - results/logs/*.pid; my scratchpad helper and lock-test scratch.
- Kept on purpose (launch.sh and the scorer use them):
  - /SSD/actquant_rloop/E-0038/HELMET (1.3 GB) and /SSD/actquant_rloop/E-0038/pydeps312 (1.1 MB);
  - /SSD/actquant_rloop/E-0038/search_tf5 (488 MB).
- Kept as cited smoke evidence: results/smoke/obj_tf5_r3/objective_last512.jsonl (the exec_7 reference record),
  results/smoke/{obj_tf5,verdict_tf5,diag_last512.json,verdict_tf5_check.json}.
- No process of mine is running; GPU 5 is free (0 MiB).

## Cleanup (12-09, exec_7)
- Deleted: /SSD/actquant_rloop/E-0038/panel_rebuilt (107 MB, the smoke's rebuilt panel; launch rebuilds it); the planted
  1,326-item copies in results/smoke/fin_{dist,hash,pipe}/verdict_tf5/ (~9 MB; regenerated by the smoke script);
  results/smoke/fin_{dist,reuse}/outputs.jsonl (~6 MB copies of real outputs).
- Kept on purpose: results/smoke/fin_*/ (verdict.json, bounds, finalize.done, stdout, provenance / blocked.json: the cited
  smoke evidence); results/smoke/fin_reuse/verdict (a symlink to results/verdict); /SSD/actquant_rloop/E-0038/search_tf5
  (used by launch.sh). results/panel/panel_items.jsonl (truncated, not ours) untouched.
- The GPU smoke process (pid 7540) ended (EXIT 0). No other process was started.
