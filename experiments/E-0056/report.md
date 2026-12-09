status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0056

**Status (exec_2 fix round, 2026-12-09, gs15 container 163f1ef530de): READY for the pre-launch check.** Fixed launch_1.md issue 1 only: code/common.py:replay_status compares gold only through w inclusive (+ 12 fixtures checked by code/gate.py). Smoke **E-0056-smoke3** (GPU 2, rc 0, 228 s) on the new tree passed every gate check; per-event outcomes identical to smoke2. Prereg lock matches (score.py lock_ok, sha256 c8d5958e…). **Code hash 645454149c11a6bf853186426bbd306d86a3380ac1704200274cec12a4042c35** (was 2a8cd528…). Heads frozen before any verdict prompt:
results/heads/heads.json sha256 ea64604be76cb5297266b5b33cbb6302199965631e031268fe8d77ec6dae71ea (run E-0056-heads2).
Not launched (brief). Launch from the project root: `bash experiments/E-0056/code/launch.sh` → two detached jobs,
**E-0056-full-b5155** (allocations 0-4, GPU 2) and **E-0056-full-b5762** (allocations 5-9, GPU 5); after both end:
`bash experiments/E-0056/code/finalize.sh` (aggregate → per_unit / registered_verdict, finalize.done, score.py →
verdict.json). Projection from the smoke (2.8 s per prompt, ~15 s per event for the 7 arms, ~40 s setup per process,
rate ~0.3 events/prompt): per allocation ≈ 5 min gen + ≈ 8 min arms → ≈ 65 min per job, ≈ 2.2 GPU-h total (budget 8).

## Milestones
- [x] code written: `code/common.py` (E-0044's, + seeds, capture cache, margins, row restores), `code/heads.py`,
  `code/scan_prompts.py`, `code/gen.py` (E-0044's + heads-hash guard), `code/arms.py`, `code/stats56.py`,
  `code/aggregate.py`, `code/known_answer.py`, `code/gate.py`, `code/smoke.sh`, `code/job.sh`, `code/run_budget.sh`,
  `code/launch.sh`, `code/finalize.sh`.
- [x] sanity tests: FP16 0/20 divergence events (seed 56002); r0 reproduces 5/5; qkS-with-every-head == full_qk on 5/5
  events (logits bit-identical); re-quantized scaled FP16 W_q/W_k == model weights (max abs diff 0); freshness 0/1,000
  overlap. full_qk vs 0.627: needs the full run (smoke 3/5).
- [x] exec_2: replay_status fix (through w only) + fixtures; E-0056-smoke3 passed the gate, hash 645454149c11….
- [x] smoke through the production scorer: 5 events (alloc 0: 3, alloc 5: 2), results/smoke/per_unit.jsonl +
  metrics.json; score.py: a value on every win / kill row, `problems: []`, lock_ok; known-answer contrast exact.
- [ ] full run launched (PI, after the pre-launch check)
- [ ] done

## Implementation choices (where the prereg leaves room)
- **Same-basis FP16 rows**: FP16 W_q / W_k = the FP16 master weight × the allocation's qkv-group AWQ scales (the exact
  in-place op `scale_ln_fcs` applies), no pseudo-quantization. Checked per allocation: pseudo-quantizing them with the
  build's q_config reproduces the model's W_q / W_k bit-exactly. Only the rows of the named heads change (query head h:
  rows 128h..128h+127 of W_q; KV group g: rows 128g.. of W_k); folded norm, v_proj, other layers untouched.
- **full_qk = all W_q / W_k rows at FP16 in the same basis** (whole-matrix copy), not E-0044's r2 rebuild: E-0044's r2
  rebuilds the model with 16-bit q/k, which makes AWQTableModel look up the (4, 4, b_v) qkv scales instead of the
  allocation's (b_q, b_k, b_v) — W_q/W_k then differ from the same-basis rows in 24 / 26 of 36 layers (max abs 3.3 / 5.2)
  and v_proj's clip context changes. The prereg's restore definition ("same AWQ-scaled basis, only rounding removed")
  and the sanity "qkS with every head selected == full_qk" fix full_qk to the same basis. The smoke also ran E-0044's r2
  (`r2_rebuild`, smoke only): 3/5, the same per-event outcomes as full_qk. This bears on the "within 0.10 of 0.627"
  sanity test (E-0044's 0.627 is the rebuild form).
- **kcG**: E-0044's RestoreCache with full-head masks on the 8 groups of G (unquantized, unpruned keys of the same
  forward written over the dequantized / ThinK-masked keys at prefill and at every residual pack).
- **Retrieval score**: FP16 Qwen3-8B (torch.float16, sdpa), greedy; at every decode step whose emitted token's first char
  is a gold value char, a head hits when its attention-logit argmax (q·k over all cached positions) is the prompt token
  that holds that gold char (token-level, since the copied token can tokenize differently from the context). 1,447
  copied steps in 50 prompts (all 50 correct).
- **Margins**: source = the prompt token holding the gold value character the scored step must emit; distractors = every
  prompt token overlapping another record's value string (the near duplicates; ~7,380 tokens per prompt); margin =
  logit(source) − max logit(distractors), logits = q·k × scaling at the scored query. "pre" = keys as they enter
  cache.update (post RoPE, before KIVI / ThinK); "read" = the keys handed to the attention kernel at that forward
  (captured by wrapping model.tf5.attention.record_interface). Event margin m = mean over the 16 heads.
- **by.layer** (per-unit breakdown; the prereg names "layer of S" without a per-event rule): the layer of the head of S
  with the lowest r0 read-back margin (outcome-free). Per-head margins by layer are in breakdown.json.
- **FP16 sanity prompts**: seed 56002 (neither head-scoring nor verdict prompts), so no verdict prompt exists before the
  head freeze; E-0044 used verdict-generator items for this.
- Freshness: the 1,000 seed-56056 prompts vs E-0022 / E-0029 (staged hash files E-0044 used), E-0044's gen rows and
  prompt scan, and E-0056's own head / sanity prompts: 0 hash, 0 key overlap (results/prompt_scan.json; finalize.sh
  rechecks every gen row's prompt hash against it).
- Decision rule in aggregate.py exactly as registered; verdict WIN if either branch, else KILL if KILL-random or
  KILL-cache, else HOLD; levels listed. Stage attribution with all rescues as denominator.

## Calls
- 2026-12-09 exec_1 · wrote the code, ran E-0056-heads (killed: relative path), E-0056-heads2 (heads + FP16 sanity),
  freshness scan (CPU), known-answer checks, E-0056-smoke and E-0056-smoke2 (gate passed), wrote launch / finalize ·
  files: experiments/E-0056/{report.md, jobs.jsonl, code/*, results/heads/*, results/prompt_scan.json, results/smoke/*,
  results/logs/E-0056-{heads,heads2,smoke,smoke2}.log}. Nothing outside experiments/E-0056 changed.

- 2026-12-09 exec_2 · fix round (launch_1.md issue 1): replay_status compares only through w (the exec_8 overrun check
  at the gold endpoint, which lies after w, is removed with it); fixtures common.replay_status_fixtures, checked in
  gate.py; ran E-0056-smoke3 (GPU 2, rc 0), regenerated smoke.md / gate.json / smoke outputs; heads.json unchanged ·
  files: experiments/E-0056/{code/common.py, code/gate.py, report.md, jobs.jsonl, results/smoke/*,
  results/logs/E-0056-smoke3.log}. Nothing outside experiments/E-0056 changed; score.py not touched.

## Breakdown and outputs
(exec_2: smoke3 reproduces every number below; same 5 events, same arm outcomes, same statuses.)
Smoke only (5 events; no conclusions). score.py per-level (qkS − kcG): budget 5.155 0.0 (n 3), 5.762 0.0 (n 2);
allocation band_5.155_01 0.0, band_5.762_00 0.0; divergence type other 0.0 (n 4), near_miss 0.0 (n 1); layer 22 0.0
(n 2), 29 0.0 (n 3). Recovery: r0 0/5, qkS 1/5, kG 1/5, kcG 1/5, kR 0/5, qkR 0/5, full_qk 3/5. Statuses: every
non-recovery is `bad` (wrong value char). Rescue patterns (qkS, kcG): both 1, neither 4.
Examples (quoted, with signals):
- alloc 5 item 7 (near_miss; generated `…-806e-876326e81e10`, gold `…-80e6-876326e81e10`): r0 emits '6' (lp −0.028;
  gold 'e' lp −4.53; event margin read +1.01); qkS emits 'e' (lp −0.0013, top-2 margin 6.91; m_read +1.38); kcG 'e'
  (lp −0.014; m_read +0.90); full_qk 'e' (lp −0.0007). All three restores win.
- alloc 0 item 3 (other; gold `…039886a58b6b`, generated `…039886b6b66b`): r0 'b' (lp −1.33; gold 'a' −2.87); qkS 'b'
  (gold lp −5.79, worse; m_read +1.39); kcG '6' (gold −2.11); full_qk 'a' (lp −0.0001, margin 9.67). Loss for qkS / kcG,
  win for full_qk.
- alloc 0 item 5 (other; output `9f7e443d-2d8c-457d-909c-555555555555`): every arm emits '2' (gold lp −23 to −27);
  full_qk fails too.

## Deviations from the prereg
- full_qk implemented in the same AWQ-scaled basis (whole-matrix FP16 copy), not by E-0044's r2 rebuild (see
  Implementation choices). Registered rows compare qkS with kcG / qkR / kG and threshold 0.45; full_qk is the reference
  row and the 0.627 sanity test. Does not change what the win / kill rows compare.
- FP16 sanity on 20 prompts of a separate seed (56002) instead of verdict prompts (order of the head freeze).

## Problems / what a fix round needs
- None blocking. score.py's point-estimate rows are kept beside registered_verdict.json (verdict of record).
- launch_1.md issue 2 (kit matter, not changed here): scripts/score.py subtracts separately rounded arm means, so a
  paired difference exactly at 0.15 (e.g. 165 vs 120 of 300 -> 0.55 - 0.40 = 0.15000000000000002) passes its strict
  "> 0.15" win row. The verdict of record is results/registered_verdict.json (code/stats56.py, exact paired sums),
  which leaves that row unmet.

## Cleanup
- exec_2: deleted code/__pycache__ (from a CPU fixture test; excluded from the hash); smoke.sh replaced smoke2's
  results/smoke outputs with smoke3's. No background process left; GPUs 2 and 5 free.
- Deleted: code/__pycache__ (made by CPU runs, excluded from the hash); the first (killed) heads output folder (empty);
  E-0056-smoke's raw outputs (replaced by smoke2's, same events / outcomes).
- Left on purpose: results/heads (frozen production heads used by the full run), results/prompt_scan.json (finalize
  rechecks against it), results/smoke/* (gate, smoke.md, known-answer fixtures A/B ~ small, read by launch.sh / audit),
  all logs and jobs.jsonl. No background process left; GPUs 2 and 5 free.
