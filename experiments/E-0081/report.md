status: done

# Report E-0081

**Status: running (launched 2026-12-10 02:17 UTC).** Weights built, sanity and smoke pass; the full run is in progress on GPUs 0, 4, 5.
- Run ids (jobs.jsonl): E-0081-think-a (GPU 0, thinking 16K sampled, batches 0-2 of 6), E-0081-think-b (GPU 4, batches 3-5), E-0081-nothink (GPU 5, non-thinking greedy + sample, 300 items) followed on GPU 5 by E-0081-ref (reference rerun of E-0068 a4 on its first batch: 100 items non-thinking, 50 items thinking).
- Expected: think lanes about 1.2 h each (E-0076: 2.4 h for 6 batches on one GPU), GPU 5 about 0.8 h. Cost so far about 0.3 GPU-h; planned total about 3.5 GPU-h (cap 5).
- To continue: when all four have an `end` line with status done in jobs.jsonl, run `bash code/finalize.sh`, then `python scripts/score.py experiments/E-0081 --out experiments/E-0081/verdict.json`.
- Weights: w4-awqclip = E-0076's awqclip76.py (byte-identical, `--bits 4 --group 128`), 396 s on GPU 0, `/SSD/huggingface/actquant_E-0081/qweights/w4-awqclip/w4.safetensors` (fingerprint 9533344aa5d73b41).
- Sanity (results/sanity.json): NLL wikitext 8x2048: BF16 2.1028, E-0068 W4 2.1073, w4-awqclip 2.1518. Relative Frobenius error 0.1022 (clip) vs 0.1237 (W4); relative output error mean 0.0059 vs 0.0038; per linear type it is higher for clip in all 10 types (in_proj_qkv .0036 vs .0021, out_proj .0093 vs .0070, o_proj .0127 vs .0049, down_proj .0083 vs .0056, q_proj .0018 vs .0009).
- Code hash (smoke and launch): b3209a793722d22071f199cdc8c9d07c727055f3fa484135fcc9dfec25c89a24
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

## Milestones
- [x] code written: code/ (E-0076 copies: awqclip76.py unchanged, gsm76.py + --bidx, arms76.py, sanity76.py, cells76.py, env.sh, step.sh; new: finalize81.py, quant.sh, smoke.sh, launch.sh, finalize.sh)
- [x] sanity test: pass (results/smoke/smoke.md)
- [x] smoke: 2 train items, per_unit.jsonl 24 lines; score.py: lock_ok true, verdict none, one problem 'no predictions block' (measurement prereg)
- [x] full run launched (run ids above)
- [ ] done (results/per_unit.jsonl complete; `python scripts/score.py` output saved as verdict.json)

## Against published work
<!-- PI, at close, from the audit's `published` lines: published vs our value, difference and tolerance,
reproduction status; for settings that cannot be compared, the difference and the claim still open -->

## Calls
2026-12-10 · exec_1: wrote code/, quantized W4 + clipping, sanity, smoke, launched the full run · files: everything under experiments/E-0081/ (code/, results/, jobs.jsonl, report.md); nothing outside; weights at /SSD/huggingface/actquant_E-0081/qweights/w4-awqclip (7 GB).

## Breakdown and outputs
<!-- score.py per-level table (every Breakdown factor); failure types counted in the outputs; 2-3 quoted examples per
arm (a win, a loss) with their signals -->

## Deviations from the prereg
- Thinking split over two GPUs as the brief allowed: same 50-item batches, caps and per-item seeds as E-0076 (gsm76.py only gained --bidx to select batches); finalize81.py merges the halves.
- Reference rerun covers the first batch of each endpoint (100 items non-thinking = E-0076's batch of 100; 50 items thinking), not exactly 50 items for non-thinking, so the batch composition equals the reused rows'.
- Launched by this call on the brief's instruction ('then run detached'), before the PI's code check of rule 8.
- cells76.py (unchanged copy) still names E-0076 paths in constants; finalize81.py uses only its load / pairing functions with E-0081 raw dirs.

## Problems / what a fix round needs

## Cleanup
Deleted: nothing yet (no stray files). Left on purpose: the new weight file (7 GB, used by the running jobs and the audit), results/smoke/ (cited), results/raw/merged is recreated by finalize.

## Result (PI, 2026-12-10 03:35 UTC; results/tables.md)
W4 AWQ asymmetric clipping vs the hybrid W4 (AWQ scale + GPTQ), KV4 + PACE48: non-thinking greedy .890 vs .867 (+.023
[-.007, .053]); thinking 16K .700 vs .807 (-.107 [-.153, -.060], 12 / 44). Use rule not met: the hybrid W4 stays.
The contrast is clip INSTEAD OF GPTQ, with clipping also on q/k and GDN projections that released AWQ leaves unclipped,
so it does not isolate clipping. W4 clip (.700) is not better than W3 clip (.740, E-0076): the two builds' order says
long-thinking accuracy is not monotone in bits here, and one build per recipe cannot tell why.
