status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0062

**Run:** `E-0062-full-g3-12090700` started 2026-12-09 07:00 UTC on gs15 GPU 3 (pid 153213, host 163f1ef530de, code_rev a87b9c2b…).
It covers 43 configs (FP16 plus 42 E-0022 configs) × 6 tasks × 100 P1 items, plus J for each config.
**Measured rate (smoke, RTX PRO 6000):** each config takes 374–388 s for the fresh-AWQ build, 1.76–1.85 s per item and about 1–2 min for J. That is about 26 min per config.
**ETA:** about 18.5 h on GPU 3 alone, so it should finish around 2026-12-10 01:30 UTC. That is about 18.5 GPU-h against the 20 GPU-h cap.
**Adding GPUs:** extra GPUs can join at any time with `bash code/launch.sh <gpu ids>`. The new jobs take only configs that are not yet claimed, and nothing is done twice. Configs are claimed in `raw/claims/`. A claim held by a run id that already has an end line in jobs.jsonl is cleared on relaunch.
**When it ends:** run `bash code/finalize.sh` (it writes `results/finalize.done` only when all 43 × 600 rows and all 43 J are present), then `python scripts/score.py experiments/E-0062 --out experiments/E-0062/verdict.json`.

## Milestones
- [x] **Code written:** code/build_inputs.py, score62.py, finalize.py, known_answer.py, smoke_check.py, job.sh, smoke.sh, launch.sh, finalize.sh.
- [x] **Sanity test, prompts:** all 600 P1 prompts (6 tasks × 100) were rebuilt on gs15, and every input_sha256 equals E-0022's stored value (results/sanity/prompt_<task>.json). Cluster order and stored hashes are the same across all 42 E-0022 configs. The panel files are in /SSD/actquant_rloop/E-0062/ (sha256: json_kv df627112…, kilt_nq 1f9f4e6d…, kilt_triviaqa e604c8fb…, kilt_hotpotqa fdb151cb…, icl_banking77 63d1da3f…, icl_clinic150 6d347da3…).
- [x] **Sanity test, FP16 gold log-prob:** this cannot run as written (see Deviations 1). The substitute compares knap7 on gs15 with the stored A100 knap7 rows on 12 items:
  - scores equal on 12/12;
  - first-token top-1 equal on 12/12;
  - gold-minus-top-1 logit equal on 10/11;
  - generated text identical on 7/12. Four of the five differences are only the stop token: gs15 ends with "\n\n" where A100 ended with "\n".

  Details are in results/smoke/smoke.md.
- [x] **Smoke** (`E-0062-smoke-r2`: fp16 + knap7, 2 items × 6 tasks, J on 2+2 windows) passed with the production driver. It wrote per_unit.jsonl, metrics.json and outputs.jsonl.
  - `scripts/score.py --results results/smoke` gives verdict "none" with the single problem "no predictions block". That is expected: this is an engineering prereg with no win/kill rows.
  - The known-answer contrast passed.
  - Code hash now: a87b9c2b044c538225d3e3dd2f0d5782c465129ac359d4315b19645100a667e5. The smoke ran on rev 20da1bf3…; the only differences are smoke_check.py (analysis only) and a deleted `__pycache__`. The production files are byte-identical to the smoke's.
- [x] **Full run launched:** `E-0062-full-g3-12090700` (jobs.jsonl has the launch and submitted lines).
- [ ] **Done:** results/per_unit.jsonl complete and score.py output saved as verdict.json.

## Calls
- **2026-12-09 exec_1.** I rebuilt the 6-task P1 panel on gs15 (6 parallel CPU jobs, 600/600 hashes equal). I wrote the driver, finalize and launch code. The first smoke failed (tf5 fresh-AWQ crash); I fixed it with a shim inside score62.py and the second smoke passed. I launched the full run on GPU 3.
  - **Files changed (all inside experiments/E-0062):** report.md, jobs.jsonl, code/*, results/inputs/cfgs.json, results/sanity/*, results/smoke/*, results/logs/*, results/RAW_POINTER.md.
  - **Outside the project root:** /SSD/actquant_rloop/E-0062/ (panel files and raw/).
  - No project code (search_tf5) was edited.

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
| knap7 | 9/12 | the same 9 as A100's stored rows |

J values from the smoke:

| config | J_gov | J_wiki | top-1 agreement (gov) |
|---|---|---|---|
| fp16 | 1.67e-4 | 1.80e-4 | 0.983 |
| knap7 | 0.0467 | 0.0625 | 0.815 |

Example outputs from the smoke:
- **Loss, hotpotqa (knap7, same on both stacks):** output ' Istanbul\n\n' against gold 'Turkey'. The gold first-token log-prob is -13.29.
- **Win, clinic150 (knap7):** output ' 94\n\n', correct. The first-token logit is 37.0 on gs15 vs 35.25 on A100.

## Deviations from the prereg
1. **FP16 gold log-prob sanity.** The prereg asks for FP16 gold log-prob on 4 items within 0.1 nats of E-0022's stored value. That value does not exist: E-0022 has no FP16 arm and stores only top-20 raw logits, no log-probs. The substitute is the knap7 gs15-vs-A100 comparison above (score, top-1 id, gold-minus-top-1 logit, raw logit differences). Raw first-token logits differ by up to 1.75 on the common top-20 tokens (bf16). This does not change any comparison; it only replaces a check that cannot be run.
2. **Fresh-AWQ build on tf5.** E-0022's scorer path (`--w_method awq`) crashed on transformers 5 at quant/awq_utils/pre_quant.py:184. In tf5 the decoder layer returns a tensor, not a 1-tuple, so `[0]` took calibration sample 0. score62.py makes the Qwen3 decoder layer return `(out,)` only while run_awq runs, which restores the 4.51 behaviour. search_tf5 is not edited.
   - This path had not run on gs15 before; E-0038 and E-0051 used `awq_table`.
   - E-0060's registered gs15 runs on `--w_method awq` will hit the same crash.
3. **Scorer reproduced inside score62.py.** Generation and scoring are copied line for line from e0013_score2.py; the unchanged file was not run as is. This was needed to add per-item resumable writes and the extra `Recorded` signals: gold first-token log-prob and margin, decision-token margin, content-step top-20.
   - The gold first token is the first non-whitespace token of tokenize(' ' + gold). It is scored only when the generated prefix before it equals the gold prefix; otherwise it is recorded as null with the reason. Step 0 is always recorded.
4. **Resident bytes.** These are measured as the parameter and buffer bytes of the built model. The weights are fake-quantized (bf16), so this is 16.38 GB for every config. The deployed size is `memory_bytes` (F.memory, the same accounting as E-0022's rows).
5. **J path.** J follows the E-0051 run51 phase_j path, fake mode only: FP16 reference = plain fp16 model, gov 16 × 8,192 and wiki 32 × 2,048 (E-0051's qwen3.pt), last 512 tokens via the KIVI cache. It is computed on the same fresh-AWQ model that generates, not on awq_table weights.
6. **FP16 arm.** The FP16 arch is E-0053 axis_impact row 0 (all 16-bit; E-0060 uses the same one). It is built through the same awq path; the AWQ calibration still runs, which costs about 6.5 min.

## Problems / what a fix round needs
- None blocking.
- **Cap risk:** the ETA of about 18.5 GPU-h is close to the 20 GPU-h cap. Most of the time per config goes to the fresh-AWQ build (about 6.3 min). Adding a GPU (`bash code/launch.sh <id>`) shortens the wall time but not the GPU-h.
- **json_kv cost:** json_kv items generate 100 tokens, and the per-item rate was measured on a 2-items-per-task mix.

## Cleanup
**Deleted:**
- /tmp/claude-0/s/194551123122/scratchpad/ka (known-answer scratch, under 1 MB);
- code/__pycache__ (left by known_answer.py, under 100 KB).

I also stopped a stray `find /` that I had started while looking for E-0022's panel (pids 145483 and 145478, killed by exact pid).

**Kept on purpose:**
- /SSD/actquant_rloop/E-0062/ (48 MB now): the panel files read by the running job, and raw/, where the full run writes;
- results/smoke/ (raw 24 rows, smoke.md, smoke_check.json, score_out.txt): cited by the audit;
- results/sanity/ and results/logs/ (build, smoke and full logs).
