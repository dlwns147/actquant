status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0062

**Runs (r1, AWQ-table weights):** `E-0062-full-g3-12090729` (GPU 3, pid 157602) and `E-0062-full-g4-12090729` (GPU 4, pid 157689).
Both started 2026-12-09 07:29:59 UTC on gs15 (host 163f1ef530de, code_rev d92835e5a5132c69cc9e66406c1c3d77cb826cb4fdfc151dd2c6f6bfc841aa70).
They share one queue of 43 configs (FP16 plus 42 E-0022 configs) × 6 tasks × 100 P1 items, plus J for each config. Each config is claimed by one job.
Both jobs were writing rows after 70 s: fp16 on GPU 3, knap7 on GPU 4.
**Measured rate (r1 smoke, plus r0's full fp16 config):**
- config build from the table: 0.6–1.8 s, against 374–393 s for fresh AWQ in r0;
- items: 1.75–1.85 s each, so about 1,050 s per config;
- J (16 + 32 windows): about 31 s.

That makes about 18 min per config.
**ETA:** 43 configs over 2 GPUs is about 6.5 h, so the run should finish around 2026-12-09 14:00 UTC. That is about 13 GPU-h against the 16 GPU-h cap.
**When it ends:** run `bash code/finalize.sh`. It writes `results/finalize.done` only when all 43 × 600 rows and all 43 J are present. Then run `python scripts/score.py experiments/E-0062 --out experiments/E-0062/verdict.json`.

**Side-by-side caveat (r1):** the gs15-vs-A100 comparison now differs in two ways at once:
- the stack: gs15 tf5, RTX PRO 6000, against the A100 engine;
- the AWQ path: table here, against fresh `--w_method awq` calibration in E-0022.

Any gs15-vs-A100 difference therefore mixes the two effects. E-0060 keeps the stack-only anchor.

**r0 discarded:** the first launch (`E-0062-full-g3-12090700`, `-g4-12090702`) used fresh AWQ and was stopped by the PI (end lines "abandoned"). Its raw rows are in /SSD/actquant_rloop/E-0062/raw/discarded_r0/:
- fp16 (600 rows + J);
- knap7 (partial);
- timing.jsonl and claims/.

The r0 smoke is in results/smoke_r0/. Neither is used by finalize.

## Milestones
- [x] **Code written:** code/build_inputs.py, score62.py, finalize.py, known_answer.py, smoke_check.py, job.sh, smoke.sh, launch.sh, finalize.sh.
- [x] **Sanity test, prompts:** all 600 P1 prompts (6 tasks × 100) were rebuilt on gs15, and every input_sha256 equals E-0022's stored value (results/sanity/prompt_<task>.json). Cluster order and stored hashes are the same across all 42 E-0022 configs. The panel files are in /SSD/actquant_rloop/E-0062/ (sha256: json_kv df627112…, kilt_nq 1f9f4e6d…, kilt_triviaqa e604c8fb…, kilt_hotpotqa fdb151cb…, icl_banking77 63d1da3f…, icl_clinic150 6d347da3…).
- [x] **Sanity test, FP16 gold log-prob:** this cannot run as written (see Deviations 1). The substitute compares knap7 on gs15 with the stored A100 knap7 rows on 12 items:
  - scores equal on 12/12;
  - first-token top-1 equal on 12/12;
  - gold-minus-top-1 logit equal on 10/11;
  - generated text identical on 7/12. Four of the five differences are only the stop token: gs15 ends with "\n\n" where A100 ended with "\n".

  Details are in results/smoke_r0/smoke.md (r0).
- [x] **Smoke** (`E-0062-smoke-r2`: fp16 + knap7, 2 items × 6 tasks, J on 2+2 windows) passed with the production driver. It wrote per_unit.jsonl, metrics.json and outputs.jsonl.
  - `scripts/score.py --results results/smoke` gives verdict "none" with the single problem "no predictions block". That is expected: this is an engineering prereg with no win/kill rows.
  - The known-answer contrast passed.
  - Code hash now: a87b9c2b044c538225d3e3dd2f0d5782c465129ac359d4315b19645100a667e5. The smoke ran on rev 20da1bf3…; the only differences are smoke_check.py (analysis only) and a deleted `__pycache__`. The production files are byte-identical to the smoke's.
- [x] **Full run launched (r0):** `E-0062-full-g3-12090700` and `-g4-12090702`. The PI abandoned both (prereg r1).
- [x] **r1 fix round (exec_2):** score62.py now builds weights with w_method `awq_table`, and the r0 run_awq shim is removed. launch.sh now treats "abandoned" end lines as ended when it clears claims. The r0 raw rows were moved to raw/discarded_r0/.
- [x] **Smoke r1** (`E-0062-smoke-r1-12090728`, rc 0): fp16 + knap7, 2 items × 6 tasks, J on 2+2 windows.
  - fp16: 10/12 correct.
  - knap7: 9/12 correct. The knap7 rows match A100 on all 12: score, first-token top-1 and generated text all equal (r0 matched text on only 7/12).
  - Config build takes 0.6–1.8 s.
  - score.py: verdict "none", lock_ok true, and the only problem is "no predictions block" (expected for an engineering prereg).
  - The known-answer contrast was rerun and passes.
  - Code hash: d92835e5a5132c69cc9e66406c1c3d77cb826cb4fdfc151dd2c6f6bfc841aa70. It is identical to the smoke's rev.
  - Details: results/smoke/smoke.md.
- [x] **Full run r1 launched:** `E-0062-full-g3-12090729` and `E-0062-full-g4-12090729` with `bash code/launch.sh 3,4`.
- [ ] **Done:** results/per_unit.jsonl complete and score.py output saved as verdict.json.

## Calls
- **2026-12-09 exec_1.** I rebuilt the 6-task P1 panel on gs15 (6 parallel CPU jobs, 600/600 hashes equal). I wrote the driver, finalize and launch code. The first smoke failed (tf5 fresh-AWQ crash); I fixed it with a shim inside score62.py and the second smoke passed. I launched the full run on GPU 3.
  - **Files changed (all inside experiments/E-0062):** report.md, jobs.jsonl, code/*, results/inputs/cfgs.json, results/sanity/*, results/smoke/*, results/logs/*, results/RAW_POINTER.md.
  - **Outside the project root:** /SSD/actquant_rloop/E-0062/ (panel files and raw/).
  - No project code (search_tf5) was edited.
- **2026-12-09 exec_2 (fix round, prereg r1).**
  - Code: switched score62.py to the AWQ table (`method w awq_table`, table save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16, as in E-0051 run51.py) and removed the fresh-AWQ tf5 shim. launch.sh now counts "abandoned" end lines when clearing claims.
  - Moved aside: the r0 raw rows to /SSD/actquant_rloop/E-0062/raw/discarded_r0/, and the r0 smoke to results/smoke_r0/.
  - Re-smoked: pass, with a build of about 1 s per config.
  - Relaunched on GPUs 3 and 4.
  - **Files changed:** code/score62.py, code/launch.sh, report.md, jobs.jsonl, results/smoke/* (new), results/smoke_r0/ (renamed from results/smoke), results/logs/E-0062-smoke-r1-12090728.log, results/logs/E-0062-full-g{3,4}-12090729.log.
  - **Outside the project root:** /SSD/actquant_rloop/E-0062/raw/ (discarded_r0/ plus the new rows). No search_tf5 edits.

## Breakdown and outputs
Pending until the full run ends; finalize.py writes the tables into results/metrics.json:
- per config × task: gs15 vs A100 accuracy, score and text agreement, generated tokens, hit_max, gold log-prob, decision margin;
- per task (all / 5.155 / 5.762): config ranking and Kendall tau-b gs15 vs A100;
- failure types per config × task;
- J (gov / wiki) and throughput per config.

**Smoke only (2 items per task, not a result):**

| config | correct | per-task notes |
|---|---|---|
| fp16 | 10/12 | hotpotqa 1/2, banking77 1/2 |
| knap7 | 9/12 | the same 9 as A100's stored rows; generated text identical to A100 on 12/12 (r1) |

J values from the smoke:

| config | J_gov | J_wiki | top-1 agreement (gov) |
|---|---|---|---|
| fp16 | 1.63e-4 | 1.67e-4 | 0.987 |
| knap7 | 0.0462 | 0.0614 | 0.807 |

Example outputs from the smoke:
- **Loss, hotpotqa (knap7, same on both stacks):** output ' Istanbul\n\n' against gold 'Turkey'. The gold first-token log-prob is -13.29.
- **Win, clinic150 (knap7):** output ' 94\n\n', correct. The first-token top-1 logit is 35.25 on both stacks (r1). The decision margin is 3.62 on knap7 and 4.5 on fp16.
- **Loss, triviaqa item 1 (knap7):** output ' 🏆\n', scored 0 on both stacks. The gold first-token log-prob is -1.89 on knap7 and -0.33 on fp16, which answered correctly.

## Deviations from the prereg
1. **FP16 gold log-prob sanity.** The prereg asks for FP16 gold log-prob on 4 items within 0.1 nats of E-0022's stored value. That value does not exist: E-0022 has no FP16 arm and stores only top-20 raw logits, no log-probs. The substitute is the knap7 gs15-vs-A100 comparison above (score, top-1 id, gold-minus-top-1 logit, raw logit differences). Raw first-token logits differ by up to 1.75 on the common top-20 tokens (bf16). This does not change any comparison; it only replaces a check that cannot be run.
2. **Weights (r1).** The weights come from the AWQ table (w_method `awq_table`), as the r1 prereg asks. They are not built by E-0022's fresh `--w_method awq`, so the A100 side-by-side mixes the stack and the AWQ path. The r0 shim for fresh AWQ on tf5 (the pre_quant.py:184 crash) was removed. E-0060's fresh-AWQ runs on gs15 still need such a shim.
3. **Scorer reproduced inside score62.py.** Generation and scoring are copied line for line from e0013_score2.py; the unchanged file was not run as is. This was needed to add per-item resumable writes and the extra `Recorded` signals: gold first-token log-prob and margin, decision-token margin, content-step top-20.
   - The gold first token is the first non-whitespace token of tokenize(' ' + gold). It is scored only when the generated prefix before it equals the gold prefix; otherwise it is recorded as null with the reason. Step 0 is always recorded.
4. **Resident bytes.** These are measured as the parameter and buffer bytes of the built model. The weights are fake-quantized (bf16), so this is 16.38 GB for every config. The deployed size is `memory_bytes` (F.memory, the same accounting as E-0022's rows).
5. **J path.** J follows the E-0051 run51 phase_j path, fake mode only: FP16 reference = plain fp16 model, gov 16 × 8,192 and wiki 32 × 2,048 (E-0051's qwen3.pt), last 512 tokens via the KIVI cache. It is computed on the same awq_table model that generates.
6. **FP16 arm.** The FP16 arch is E-0053 axis_impact row 0 (all 16-bit; E-0060 uses the same one). In the table path, a linear at 16 bits stays FP16, so the build takes 1.8 s.

## Problems / what a fix round needs
- None blocking.
- **GPU-h:** about 13 GPU-h for the r1 run, plus about 1.2 GPU-h already spent by r0 (abandoned) and the smokes. The cap is 16 GPU-h.
- **json_kv cost:** json_kv items generate 100 tokens, and the per-item rate was measured on a 2-items-per-task mix.

## Cleanup
**Deleted:**
- /tmp/claude-0/s/194551123122/scratchpad/ka (known-answer scratch, under 1 MB);
- code/__pycache__ (left by known_answer.py, under 100 KB).

I also stopped a stray `find /` that I had started while looking for E-0022's panel (pids 145483 and 145478, killed by exact pid).

**Deleted (exec_2):** the scratch output of the known-answer rerun (/tmp/claude-0/s/566555769208/scratchpad/ka, under 1 MB) and code/__pycache__.

**Kept on purpose:**
- /SSD/actquant_rloop/E-0062/raw/discarded_r0/ (r0 rows, 2.3 MB): kept so the PI can compare fresh AWQ with the table on fp16 / knap7. It can be deleted after the PI reads this report.
- results/smoke_r0/: the r0 smoke, cited by the exec_1 audit trail.
- /SSD/actquant_rloop/E-0062/ (48 MB now): the panel files read by the running job, and raw/, where the full run writes;
- results/smoke/ (r1: raw 24 rows, smoke.md, smoke_check.json, score_out.txt): cited by the audit;
- results/sanity/ and results/logs/ (build, smoke and full logs).
