status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0059
Feasibility: pre-attention spike writers vs output-Fisher weight restore, Qwen3.5-2B, weight RTN g128, KV / state BF16.
No predictions block: `verdict.json` = "none" (score.py: "no predictions block"; lock_ok true). Facts only.

## Milestones
- [x] code written: code/common59.py (copied E-0058 generator / locked answer rule / stops / answer(), + MK-NIAH
      generator, weight arms, byte accounting), stats59.py, step1_summary.py, fisher59.py, arms59.py, run59.py,
      sanity59.py, aggregate59.py, examples59.py, launch_one.sh, launch.sh, finalize.sh
- [x] sanity test: base3 + BF16 restore of all 186 decoder linears = BF16 logits, max |d| 0.0 on 4 prompts (tol 1e-3);
      spike / fisher / rand extra bytes 26,214,400 B each (diff 0 B, tol 80 B = one group); ref vs BF16 on MK-NIAH:
      100 vs 100 correct (0 pp, tol 3 pp) — results/smoke/smoke.md, results/sanity_b3.json
- [x] smoke through the production scorer (2 MK-NIAH + 2 lookup items, all 7 arms; per_unit.jsonl + metrics.json;
      score.py runs, verdict none); known-answer contrast in smoke.md (signs and sizes match)
- [x] full run: E-0059-p1-mkniah16k, E-0059-p1-lookup8k (bf16 / ref / base3), E-0059-p2-b3-mkniah16k,
      E-0059-p2-b3-lookup8k (spike / fisher / rand); plus E-0059-step1, E-0059-fisher-b3; all rc 0 (jobs.jsonl)
- [x] done: results/per_unit.jsonl (2400 lines), results/summary.json, results/full/tables.md, results/outputs.jsonl
      (1200 rows), results/examples.md, results/finalize.done, verdict.json

Code hash at smoke and at the pass-2 launch: 8c9aa346fdcdf86bc399c8205a3f6cb51dd4cb95bfa4f18bac1bddcad2cd7981.
Final (after adding examples59.py and reordering finalize.sh, post-processing only): 0684b26ac21d76db04d3cce9e181b719f879c498c51284608d7e6c16c1705963.

## Results (items (1)-(6) of the prereg)

**Feasibility conditions (prereg Actions line):**
| condition | measured | holds? |
|---|---|---|
| layout verified | 24 layers, GDN x3 + full attention at 3, 7, 11, 15, 19, 23; output gate present (q_proj 4096 = 2 x 8 x 256) | yes |
| spike at attention inputs in BF16 | max abs(h) / rms(h) = 63 / 51 / 35 / 37 / 60 / 37 (L3..L23); absolute top-1 only 4.6-22 | relative outlier yes; not "massive" in absolute size |
| spike distorted by base3 | top-4 magnitude base3 / BF16 = 0.97 / 1.00 / 0.94 / 0.94 / 0.99 / 0.98; top-1 entry the same at every layer | small distortion (<= 6 %) |
| gap >= 10 pp (base3) | MK-NIAH 21 pp (21 / 0 discordant), lookup 64 pp (64 / 0) | yes (base2 not needed) |
| Fisher overlap with writers < 0.8 | Jaccard 0.031 (727 shared rows of 12,288 spike rows / 11,602 fisher rows) | yes |

**(1) Layout** — results/step1/stats.json `layout`: layer_types L L L F x 6, full attention [3, 7, 11, 15, 19, 23], pre-attention
GDN layers [2, 6, 10, 14, 18, 22], attn_output_gate true (gate in q_proj).

**(2) Spike statistics** (32 prompts = first 16 MK-NIAH + first 16 lookup items, first 4096 context tokens; results/step1/summary.json):
| full-attn layer | top entries (token, channel) x count/32, BF16 | mean |top-1| BF16 / base3 | max/rms BF16 | share of h written by j-1 out_proj / down_proj / earlier | ablation reduction j-1 out_proj / down_proj | largest single writer of top-1 | sink mass token 0 BF16 / base3 | top-4 set overlap 16 vs 3 |
|---|---|---|---|---|---|---|---|---|
| 3 | (0,1201) 32, (1,1201) 26 | 4.6 / 4.3 | 63 | 0.56 / -0.20 / 0.65 | 0.42 / -0.15 | 2.mixer 32/32 | 0.007 / 0.009 | 0.39 |
| 7 | (0,255) 32, (0,1214) 32 | 5.6 / 5.6 | 51 | 0.46 / 0.03 / 0.51 | 0.52 / 0.03 | 6.mixer 32/32 | 0.040 / 0.048 | 0.52 |
| 11 | (0,255) 32 | 4.5 / 4.6 | 35 | 0.12 / 0.06 / 0.82 | 0.12 / 0.06 | 6.mixer 31/32 | 0.045 / 0.042 | 0.32 |
| 15 | (0,255), (0,1214), (0,1201) 32 each | 7.9 / 7.3 | 37 | 0.01 / 0.69 / 0.29 | 0.01 / 0.69 | 14.down_proj 32/32 | 0.058 / 0.044 | 0.53 |
| 19 | (2,1201) 32, (17,1201) 16 | 22.0 / 20.0 | 60 | 0.16 / 0.27 / 0.57 | 0.28 / 0.30 | 18.down_proj 32/32 | 0.010 / 0.010 | 0.53 |
| 23 | scattered (t, 1201), no fixed token | 22.4 / 22.0 | 37 | 0.05 / 0.05 / 0.90 | 0.09 / 0.05 | 20.mixer 31/32 | 0.084 / 0.004 | 0.28 |
Facts: the layer just before the attention layer writes the top-1 entry at L3, L7, L15, L19 (4 of 6); at L11 and L23 the
entry is carried from L6 / L20. The sink mass on token 0 (128 query positions per prompt, mean over heads) is 0.7-8.4 %,
and on the spike tokens 0.3-5.9 %: no attention sink of the size the source paper reports (99 %) at these layers.
Spike writers used by the arms (argmax ablation reduction per pre-attention layer): 2.out_proj, 6.out_proj,
10.out_proj, 14.down_proj, 18.down_proj, 22.out_proj (results/step1/spike_writers.json; 18: 0.300 vs 0.282, near tie).

**(3) Accuracy per arm** (100 items each; resident decoder-linear bytes: bf16 2618 MiB, ref 1350, base3 532, spike / fisher / rand 557 MiB each = +4.7 %):
| task | bf16 | ref | base3 | spike | fisher | rand |
|---|---|---|---|---|---|---|
| MK-NIAH 16K acc | 1.00 | 1.00 | 0.79 | 0.77 | 0.97 | 0.86 |
| MK-NIAH wrong_record | 0.00 | 0.00 | 0.20 | 0.21 | 0.02 | 0.14 |
| lookup 8K acc | 0.99 | 0.99 | 0.35 | 0.45 | 0.72 | 0.38 |
| lookup wrong_record | 0.01 | 0.01 | 0.12 | 0.22 | 0.07 | 0.06 |
| lookup malformed | 0.00 | 0.00 | 0.53 | 0.33 | 0.21 | 0.56 |
Per depth decile (results/full/tables.md 3b): fisher >= spike in all 10 deciles on both tasks (ties: MK d1, d7, d8;
lookup d5); spike never exceeds fisher in any decile. Deciles hold 4-15 items each.

**(4) Base-to-ref gap**: MK-NIAH base3 21 pp (ref-only 21, base-only 0); lookup 64 pp (ref-only 64, base-only 0).
bf16 vs ref: 0 pp on both (0 / 0 discordant).

**(5) Restore arms** (paired, 100 items):
| task | spike vs fisher (spike-only / fisher-only) | spike vs rand | fisher vs rand | recovery spike / fisher / rand |
|---|---|---|---|---|
| MK-NIAH 16K | 2 / 22 (24 discordant) | 5 / 14 (19) | 14 / 3 (17) | -0.10 / 0.86 / 0.33 |
| lookup 8K | 5 / 32 (37) | 18 / 11 (29) | 37 / 3 (40) | 0.16 / 0.58 / 0.05 |
Jaccard (fisher rows vs spike-writer rows) 0.031; spike tensors hold 3.1 % of the total Fisher mass; the fisher arm's rows
hold 47.7 %. Fisher rows by type: mlp.down_proj 4440, linear_attn.out_proj 2771, mlp.up_proj 1477, self_attn.v_proj 782,
in_proj_qkv 609, gate_proj 594, in_proj_z 471, o_proj 206, q_proj 139, k_proj 68; by tensor: 0.out_proj 2048 (all rows),
0.down_proj 1960, 2.down_proj 1227, 1.down_proj 855, 2.out_proj 720 (the overlap with the spike set) — concentrated in layers 0-3.

**(6) Cost and projection**: seconds per item per arm (prefill + answer, B=1): MK-NIAH 16K 2.31-2.36 s, lookup 8K 1.59-1.86 s
(measured with two of this experiment's jobs sharing each GPU from 05:02 to 05:13). Fisher: 32 dev prompts, 351 s total incl.
load (10.7 s / prompt), peak 10.5 GB, at base3 weights. Projected verdict n for the decisive run (spike vs fisher):
lookup 8K: discordant rate 0.37, >= 40 discordant needs n = 109, SE(recovery difference) <= 0.05 needs n = 362 -> 362 items,
0.87 GPU-h (5 arms); MK-NIAH 16K: rate 0.24, n = 167 for 40 discordant, n = 2177 for SE <= 0.05 (gap only 21 pp) -> 7.0 GPU-h.
GPU-h used by this call: about 0.9 (GPUs 0 and 2).

## Breakdown and outputs
Failure types (results/examples.md): MK-NIAH errors are almost all wrong_record (another needle's 7-digit value): base3 20 of 21,
spike 21 of 23, rand 14 of 14, fisher 2 of 3; no cap hits; mean 9.0 generated tokens in every arm. Lookup: base3 errors are mostly
malformed (53: e.g. ' 11.', ' a large fish.', ' **small**.'; 58 answers carry markdown '*'), spike shifts malformed to
wrong_record (33 malformed, 22 wrong_record), rand keeps malformed (56; 5 cap hits with long refusals "not explicitly defined in the
text ..."), fisher 21 malformed / 7 wrong_record. bf16 / ref: 99 correct, 1 wrong_record (same item).

Examples (first-answer-token margin = log p of the gold value's first token minus the best other record's / needle's first token):
- base3 loss, MK `mk59101-13` gold 9211101 -> '8568889.' (wrong_record), margin -0.25; ref margin 9.25.
- fisher win, same item -> '9211101.' (correct), margin 1.00; spike -> '8568889.' margin -2.50; rand -> '8568889.' margin -1.88.
- spike win, MK `mk59101-15` gold 7264046 -> '7264046.' margin 0.38 (base3 '6912740.'); fisher loss on it -> '6912740.' margin -0.63.
- spike loss, lookup `s59001-0` gold 'fancy salmon' -> ' wet robin.' (wrong_record), margin -2.12; base3 ' 11.' (malformed, -2.38);
  fisher ' not explicitly defined in the text.' (-2.19); ref ' fancy salmon.' (9.94).
- fisher / spike win, lookup `s59001-11` gold 'thick eagle' -> ' thick eagle.' (margins 4.25 / 4.44); base3 ' **small**.'.
- rand win, lookup `s59001-10` gold 'huge carp' -> ' huge carp.' margin 3.38; base3 ' a large fish.'; fisher ' the old mouse.' (malformed, margin 1.38).
Median first-token margin: MK bf16 9.94, ref 10.00, base3 1.19, spike 1.50, fisher 2.44, rand 1.87; lookup bf16 9.25, ref 9.34,
base3 -0.06, spike 0.47, fisher 3.22, rand 1.09.

## Deviations from the prereg
1. Step 1 used the first 4096 context tokens of each of the 32 prompts (prereg: "32 prompts", length not stated); the sink mass
   uses 128 evenly spaced query positions in [64, 4096) per prompt, computed beside the unchanged sdpa call. Does not change
   any arm comparison; spikes sit at tokens 0-2 except L23.
2. Spike arm = one tensor per pre-attention layer (the larger ablation reduction), 6 tensors, including L10 and L22 where the
   top-1 entry is carried from earlier layers (decomposition) and the reduction is only 0.12 / 0.09. An arm restricted to the
   4 layers where the pre-attention layer writes the spike was not run.
3. Empirical Fisher computed at the base3 weights (prereg does not say which); 16 MK-NIAH + 16 lookup dev prompts (seeds 59201 /
   59002); rows ranked by Fisher alone (not per byte), last row restored partially by groups (diff 0 B here).
4. MK-NIAH generator (new): 4 needles 'One of the special magic numbers for <adj>-<animal> is: <7 digits>.' in wikitext,
   distinct first digits per prompt, answer prefix ending in a space so the first generated token is the first digit.
5. base2 ran only in the smoke (base3 gap >= 10 pp on both tasks, so not registered for the full run).
6. Pass 2 was launched at 05:02 from the interim pass-1 gap (MK 9/47 and lookup 35/56 lost), before pass 1 finished; the final gap
   (21 / 64 pp) confirms base3.
7. Bookkeeping: E-0059-step1 was started before its jobs.jsonl line and without the self-recording end line (lines appended
   from the log stamps); the fisher-b3 launch wrote one line with an empty run_id, corrected by the next line (pid 126046).

## Problems / what a fix round needs
None blocking. For the decisive prereg: the MK-NIAH gap at base3 is 21 pp, so SE <= 0.05 on recovery difference needs ~2200 items
there; lookup 8K needs ~360. Seeds 59001, 59002, 59101, 59201, 59301 are used (results/dev_seeds.json).

## Calls
- 2026-12-09 04:50-05:16 · exec_1: wrote code/, ran step 1, sanity, smoke, Fisher, passes 1-2, finalize, score.py · files: all
  under experiments/E-0059/ (code/*, results/*, jobs.jsonl, report.md, verdict.json); nothing outside it.

## Cleanup
- Deleted: code/__pycache__ (tiny); scratch file /tmp/claude-0/s/968663702341/scratchpad/gen.txt (8 KB).
- Kept on purpose (whole results/ is 8.1 MB): results/smoke/* (cited by smoke.md: rows, per_unit, sanity, 2-prompt Fisher, arms_b3),
  results/full/rows_*.jsonl (raw outputs), results/fisher_b3/fisher_rows.pt (arms source), results/step1/stats.json, logs.
- No background process left; GPUs 0 and 2 released.
