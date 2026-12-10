status: done

# Report E-0086
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

**Launched 2026-12-10 ~03:50 UTC.** Run ids (jobs.jsonl): E-0086-awqonly (GPU 0, arm w4-awqonly), E-0086-awqclipstd (GPU 2, arm w4-awqclipstd). Each runs non-thinking greedy + sample (1K, 300 items), then thinking 16K sampled (6 batches of 50), with E-0081's runner, items and seeds. Expected about 2.5-3 h each (about 6 GPU-h of the 7 cap). Done already: E-0086-quant-awqonly (196 s), E-0086-quant-awqclipstd (351 s), E-0086-sanity, E-0086-smoke2-w4-awqonly, E-0086-smoke2-w4-awqclipstd.
- To continue: when both run ids have an `end` line with status done in jobs.jsonl, run `bash code/finalize.sh` (in experiments/E-0086), then `python scripts/score.py experiments/E-0086 --out experiments/E-0086/verdict.json` from the project root.
- Code hash (launch): 3047f3107dc9d928d8d8361ec555e00f2dc6ad338089bcd3c5723bf0150fe1df

## Milestones
- [x] code written: code/ = E-0081 copies (gsm76, arms76 with the two new arm names, cells76, sanity76, env, step) + awqclip76.py with `--clip all|std|none` (only change: skip the clip search and use the unclipped group max / min) + quant.sh, smoke.sh, launch.sh, finalize.sh, finalize86.py
- [x] switch check: `--clip all`, layers 0-3 (3 GDN + 1 attention, 25 linears) bit-identical to E-0081 w4-awqclip, max abs diff 0 (results/smoke/repro_check.txt)
- [x] sanity (wikitext NLL as E-0081): BF16 2.1028; E-0068 W4 2.1073; w4-awqonly 2.1529; w4-awqclipstd 2.1614; E-0081 clip-all 2.1518. Tolerance +0.10: pass. Mean relative output error: W4 .0038, awqonly .0071, clipstd .0060, clip-all .0059.
- [x] smoke: 2 train items per arm through the production runner (think cap 2048), finalize86.py --smoke_cap 2048 -> per_unit.jsonl 50 lines; score.py: lock_ok true, verdict none, one problem 'no predictions block' (measurement prereg) (results/smoke/smoke.md)
- [x] full run launched
- [ ] done (finalize.sh, score.py)

## Builds (facts)
- w4-awqonly: AWQ scale search, clipping off, no GPTQ; 0 of 200 linears clipped.
- w4-awqclipstd: AWQ scale + clip search, no GPTQ. NOT clipped: q_proj (8 layers), k_proj (8), GDN in_proj_qkv (24). Released auto_clip skips names containing q_ / k_ / query / key / Wqkv; GDN in_proj_qkv is the fused q,k,v projection (the Wqkv analogue; its literal name matches none of those strings, so a literal reading would clip it: my choice). Clipped: v_proj, o_proj, GDN in_proj_z, out_proj, gate / up / down in all layers. in_proj_a / in_proj_b stay BF16 as in E-0081.
- Weights: /SSD/huggingface/actquant_E-0086/qweights/{w4-awqonly,w4-awqclipstd}/w4.safetensors (7 GB each); fingerprints in results/sanity.json. One build per recipe.

## Against published work
<!-- PI, at close -->

## Calls
2026-12-10 · exec_1: clip switch in awqclip76.py, switch check, two builds, sanity, smoke, launched both arms · files: all under experiments/E-0086/ (code/, results/, jobs.jsonl, report.md); nothing outside; weights under /SSD/huggingface/actquant_E-0086/. A stray `bash code/finalize.sh` ran by a shell quoting slip before the jobs ended: it printed 'not done' and wrote nothing.

## Breakdown and outputs
Pending the full run (finalize writes results/tables.md, examples.md, outputs.jsonl).

## Deviations from the prereg
- Launched on the brief's instruction, before the PI's code check of rule 8.
- Reused references (w4 = E-0068 a4, w4-awqclip = E-0081) are not rerun; thinking is one sequential lane per arm instead of split halves.

## Problems / what a fix round needs
None so far.

## Cleanup
Deleted: temporary 4-layer test weights (/SSD/huggingface/actquant_E-0086/tmp, ~1 GB), smoke scratch copies, __pycache__. Left on purpose: the two 7 GB weight files (running jobs, audit), results/smoke/raw (cited), logs.

## Score (PI, 06:35 UTC)
finalize done; score.py verdict none (no predictions block; use rule only). Thinking 16K: awq-only .820, w4 GPTQ .807, BF16 .827, clip-std .723 (clip effect -.097 [-.143,-.050]). Audit_1 running.
Audit_1 (06:28): measurement verified (intervals recomputed); pass false only because the use rule could clear the clipped dense table from 4B data; dense clipping fitness unresolved. Two inspected clipped failures reached the gold number in thinking but hit the cap.
