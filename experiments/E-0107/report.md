status: running

# Report {id}
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

## Milestones
- [x] code written: code/tf107.py (forced pass, one arm), code/val107.py (screen vs generation), code/gen107.py (E-0100 per-item accuracy), code/sjob.sh + slurm107.sbatch (E-0106 copies)
- [ ] sanity test: NOT RUN (no GPU granted yet; smoke queued 3x, see below). val107.py was run on synthetic per-token data (scratchpad) and on the real gen_acc.json: it runs end to end
- [ ] smoke through the production scorer (1-2 units; per_unit.jsonl written; score.py runs)
- [~] full run QUEUED (not running): E-0107-tf-A0 (afterok smoke-h200), then E-0107-tf-{R,K,K2,S5,Sb,K3S5,K2S5} (afterok A0), all h200 pool, 12 h limit; ids in jobs.jsonl
- [ ] done (results/per_unit.jsonl complete; `python scripts/score.py` output saved as verdict.json)

## Against published work
<!-- PI, at close, from the audit's `published` lines: published vs our value, difference and tolerance,
reproduction status; for settings that cannot be compared, the difference and the claim still open -->

## Calls
- 2026-12-12 · exec_1: wrote the code, queued smoke + 8 arm jobs, no GPU time received in this call · code/*, results/gen_acc.json, results/logs, jobs.jsonl
<!-- one line per executor call: date · what it did · files changed -->

## Breakdown and outputs
<!-- score.py per-level table (every Breakdown factor); failure types counted in the outputs; 2-3 quoted examples per
arm (a win, a loss) with their signals -->

## Deviations from the prereg
<!-- each: what, registered, ran, does it change what the win / kill rows compare -->

## Problems / what a fix round needs

## Cleanup
<!-- deleted (paths, size); left on purpose (path, why) -->


## exec_1
**Status: code written, nothing has run on a GPU.** The Slurm GPU pools are saturated by the E-0100 / E-0106 queues; gs15 has no GPU with < 1 GiB used (checked: 13-85 GiB used on all 8), so the free-GPU pattern was refused.
Smoke is queued three times (rtx 1764911, h200 1764927, h200zt 1764928; Slurm start estimates 12-14 to 12-15). The full runs depend on the h200 smoke (`afterok:1764927`):
A0 (1764930), then R K K2 S5 Sb K3S5 K2S5 (1764931-1764937, `afterok` A0). If the h200 smoke fails they stay in DependencyNeverSatisfied and must be cancelled. If the rtx smoke runs first and passes, the h200 dependency still holds; resubmit without it if that is faster.

**Design as built (tf107.py)**
- Traces: E-0100 raw98g R-arm rows (R_e90 + R_new200, 400 items), gen_ids cut at 16,384, sorted longest first. Prompt re-tokenised and asserted equal to the row's prompt_len.
- Forced through engine.run's choose(): the returned token is gen[n]; item cap = its forced length; the step predicting token n stores log p of gen[n]. Every row runs exactly its own length, so every arm has the same schedule.
- A0 pass writes per item lp, plus A0's top-64 ids and log-probs (float32). Other arms read those and store lp, **truncated KL(A0||arm) over A0's top-64** (a lower bound of the full KL; the covered A0 mass `cov` is stored with it), not the full-vocabulary KL. dNLL = -(lp_arm - lp_A0) is computed offline.
- Resumable per item (results/tf/<arm>/<id>.npz). Self-check: `--arm A0 --tag _chk` compares against tf/A0, so dNLL and KL must be exactly 0 (the smoke does this, plus K2S5).
- Smoke = 4 items spread over lengths x 512 tokens: A0, A0_chk, K2S5. Output in results/smoke(_h).

**Wall time per arm: not measured.** Estimate: this is the engine's normal one-token decode, so it costs about what generation costs, not 10-20 min. E-0100's R_e90 generation (200 items, 32K cap) took 10,788 s at 288 tok/s on an RTX Pro 6000. The 400 traces here are about 3-4M tokens, so about 3-4 h per arm at B 128 on RTX, less on H200. The prereg's 10-20 min per arm does not hold. A faster screen would need a different forward (e.g. a chunked prefill-style pass that applies the codecs per position), which is a different tool.

**Memory risk:** A0 keeps bf16 KV (~42 KB/token). At B 128 and Tmax ~17K that is ~90 GB, so A0 fits H200 but not an RTX Pro 6000 (E-0106 used MF 32 for A0). All arms use B 128 so the batch composition is the same. If A0 OOMs on H200, rerun with a smaller B (resumable); note that this makes A0's batch differ from the arms'.

**Validation (val107.py), defined and tested only on fake per-token data**
- Bins = E-0100 fp-length bins. Screen cost of arm X in a bin = mean over its items of [mean dNLL_X - mean dNLL_R] over the first min(n, 4K / 8K / 16K / 16K / 16K) tokens. Generation cost = 100 (acc_R - acc_X) from the E-0100 g32 raw98g rows. Both are relative to R, per MB freed vs R: KV = 2,048 B x (4 - bits) x mean total length of the bin; S5 41.24 MB; Sb 25.17 MB; combos add. The g128 scale bytes (512 B/token) are the same at every bit width, so they cancel against R.
- Verdict rule (as in the docstring): WIN = in every bin and pair where generation resolves the KV-vs-state order (paired bootstrap 95% CI excludes 0) the screen has the same sign, and pooled Spearman >= .7 over (bin, arm) cells; KILL = the sign disagrees in any resolved bin; else INCONCLUSIVE. Pairs: K3 and K2 against S5 and Sb.
- Generation accuracies for the validation are in results/gen_acc.json (R .78, K3 .762, K2 .698, S5 .652, Sb .542 on 400 items; K3S5 .647 on 400; K2S5 only 272 of 400 items so far, those bins use the common items of each pair).

## Deviations from the prereg
- Wall time target (10-20 min per arm) is not achievable with the engine path; see above. Not a change in what is compared, a change in what the screen costs.
- KL is truncated to A0's top-64 (allowed by the call), not full-vocabulary.
- Screen vs generation comparison is made relative to R (6 compressed arms: K3, K2, S5, Sb, K3S5, K2S5), not 7 arms vs A0, because E-0100 has no A0 generation arm; R's own cost vs A0 is reported in the window table. The generation rows are g32 (raw98g) while the screen runs at g128; the g128 raw98j rows are not complete.
- Trace source is the g32 R-arm generation, not a g128 one, as registered (raw98g).

## Problems / what a fix round needs
- GPU access: no free GPU in this call. Next call: read results/logs/E-0107-smoke*.log, check A0_chk == 0 exactly, then let the arm jobs run and run `python3 code/val107.py` (numpy only, from a directory that is not results/) once tf/<arm> files exist.
- Untested code paths: the choose() hook with `lg` of shape [MF, V] and the prefill call `lg.view(1,-1)`, np.savez per item, and the A0 reference loading. Any failure shows in the smoke log first.

## Cleanup
- results/gen_acc.json (kept, input to val107). results/tf and results/smoke* will hold ~1.5 GB of A0 top-64 per-token data (kept on purpose; delete results/tf/A0 after val107 if space matters). Fake test data lives only in the session scratchpad.
