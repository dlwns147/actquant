status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0054

Full run launched 2026-12-09 ~00:06 UTC (after the smoke passed). 11 detached jobs on gs15 (container 163f1ef530de):

| run id | GPU | pid | what |
|---|---|---|---|
| E-0054-gsm8k-4b-fp / -kv4 / -s8 / -s8ef | 3 | 55486 / 55500 / 55514 / 55531 | hybridquant run_gsm8k.py, 200 problems, published settings |
| E-0054-niah-pace-4b | 3 | 55545 | NIAH 16K 50 prompts x {fp, KV2}, then PACE 32K PPL {none, pace48} |
| E-0054-gsm8k-2b-fp / -kv4 / -s8 / -s8ef | 4 | 56630 / 56644 / 56658 / 56672 | same, Qwen3.5-2B |
| E-0054-niah-pace-2b | 4 | 56686 | same, 2B |
| E-0054-trace-4b | 4 | 56700 | trace NLL, 50 E-0049 items x {fp, gga4, stepquant4} |

Expected wall time (from the smoke): 4B GSM8K about 25 batches x ~470 s = ~3.3 h (the long pole); 2B GSM8K ~1.7 h;
trace ~3 h. GPU time is about 2 GPUs x ~3.5 h = ~7 GPU-h of the 16 budgeted (the GPUs are shared by the concurrent jobs).
**Next call:** once every run id has a `done` line in jobs.jsonl: `bash experiments/E-0054/code/finalize.sh` (writes
results/per_unit.jsonl, outputs.jsonl, metrics.json, acceptance.md, finalize.done), then
`python scripts/score.py experiments/E-0054 --out experiments/E-0054/verdict.json`, then fill "Breakdown and outputs".

## Milestones
- [x] code written: code/{env.sh, job.sh, sanity.py, smoke.sh, pace_ppl.py, trace_nll.py, diag_ppl_ref.py, finalize.py,
  finalize.sh, known_answer.py, launch.sh, port_hybridquant.patch, configs/*.yaml}. Repos cloned to
  /SSD/actquant_rloop/E-0054/{hybridquant @5032cac, StateQuant @71d6db6}
- [x] sanity test: the identity quantizers equal BF16 exactly on 2B and 4B (max |logit diff| 0.0 over prefill + 32
  greedy decode steps; hybridquant 16/16 with hooks installed; statequant Identity with a no-buffer schedule).
  hybridquant hook coverage PASS (every attention and GDN layer). The BF16 GSM8K 4B check (within 0.05 of 0.600) needs
  the full run (smoke n=5: 0.80).
- [x] smoke through the production scorers (5 units per arm; trace 2 items x 256 tokens): results/smoke/smoke.md,
  per_unit.jsonl (112 rows), metrics.json, acceptance.md; `score.py --results results/smoke` rc 0, verdict "none",
  only problem "no ```predictions block" (engineering prereg, no win/kill rows), lock_ok true. Known-answer contrast
  PASS (results/smoke/known_answer.json). Code hash at the passing smoke 327d435de98c9e44…; at launch 44d80777…
  (launch.sh only).
- [x] full run launched (run ids above, jobs.jsonl)
- [ ] done

## Port to the transformers 5.26 stack (every change)
- hybridquant: `scripts/run_niah.py` and `src/hybridquant/data.py`: `load_dataset("Salesforce/wikitext", …)` ->
  `load_dataset("wikitext", …)` (the offline cache only has the `wikitext` id; same WikiText-2 raw data).
  code/port_hybridquant.patch. Nothing else: its cache hooks (`DynamicLayer.update`,
  `LinearAttentionLayer.update_recurrent_state`, `is_recurrent_states_initialized`) exist unchanged in 5.26.
- StateQuant: no source change. In code/trace_nll.py the STEPQuant `finalize` is called with device="cuda" (statequant's
  `calibrate` calls it with the CPU default, a >20 min CPU fit; the repo provides the CUDA fit).
- Environment: no flash-linear-attention / causal-conv1d in the container, so both repos run on transformers' reference
  PyTorch GDN path (the papers used fla kernels). Hub kernels off (offline). Models loaded from local paths
  (4B: /SSD/actquant_rloop/models/Qwen/Qwen3.5-4B, 2B: /SSD/huggingface/Qwen/Qwen3.5-2B), bf16, sdpa.

## Smoke values (n = 5 per arm; not a result)
| arm | 4B | 2B |
|---|---|---|
| GSM8K fp / kv4 / s8 / s8ef | 0.80 / 0.60 / 0.40 / 0.20 | 0.20 / 0.20 / 0.00 / 0.00 |
| GSM8K 4096-token cap hits (of 5) | 4 / 2 / 3 / 4 | 4 / 5 / 5 / 5 |
| NIAH 16K fp / KV2 | 5/5 / 5/5 | 5/5 / 3/5 |
| 32K PPL none / PACE-4/8 (1 window) | 11.505 / 10.433 | 10.410 / 11.547 |
| trace NLL fp / gga4 / stepquant4 (2 items, 256 tok) | 0.1078 / 0.1268 / 0.1419 | - |

Facts to carry into the full-run reading:
- 4B BF16 32K PPL on WikiText-103 test is 11.50 in this protocol, against the PACE paper's 7.687 for PACE-4/8; on the
  smoke window PACE-4/8 has a lower PPL than BF16 on 4B (10.43 < 11.50) and a higher one on 2B. StateQuant ships no 32K
  PPL script, so code/pace_ppl.py follows its examples/presets_loss.py prompt path (corpus WikiText-103 test, calibration
  on the first 8 x 2048 tokens). The unpatched forward equals statequant Identity in 256- and 4096-token pieces exactly
  (results/smoke/diag_ppl_ref.jsonl), so the chunked path is not the cause.
- The published GSM8K BF16 accuracy of 0.600 comes with 97/200 cap hits at 4096 tokens (published rows).
- statequant's DEFAULT Schedule is not an identity (int8 k/v decode buffer): Identity under it moves 4B logits by up to
  28.6 and changes greedy tokens.

## exec_2 (fix round, 2026-12-09)
- Cause: `E-0054-niah-pace-4b` (GPU 3) finished NIAH (results/niah/4b.jsonl, 100/100 rows: fp acc 1.000, KV2 0.960)
  and then hit `torch.OutOfMemoryError` in code/pace_ppl.py:41 (`model.lm_head(h[s:e])`, needed 3.79 GiB, 810 MiB
  free). GPU 3 was shared with the four 4B GSM8K cells (pids 55496/55512/55525/55542, ~79 GB together). The job
  itself held 16.3 GB. This is memory contention, not a code bug: the same script ran rc 0 on 2B, and the 4B rerun on a
  free GPU ran rc 0. results/pace/4b.jsonl was empty (0 rows) before the rerun.
- Fix (registered procedure unchanged): relaunched the same command on the free GPU 1 (0 MiB at launch) with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (an allocator setting with no numeric effect). Script:
  code/relaunch_niah_pace_4b_r2.sh. run_niah.py resumed from the existing file (0 to do, 50 done per cell), so NIAH
  rows were not recomputed. code/pace_ppl.py is unchanged.
- Run: `E-0054-niah-pace-4b-r2` (`supersedes: E-0054-niah-pace-4b`), pid 81049, host 163f1ef530de, GPU 1. It ended
  **done, rc 0** (start 1796781955, end 1796782069). It wrote results/pace/4b.jsonl with 18 rows (8 windows + summary
  for each of none and pace48). Summary NLL: none 2.23756 (PPL 9.370), pace48 2.16915 (PPL 8.751).
- Code changes: added code/relaunch_niah_pace_4b_r2.sh. code/finalize.sh now requires `E-0054-niah-pace-4b-r2`
  where it required `E-0054-niah-pace-4b`. New code hash: `6780c303dd292c93` (the r2 launch line shows
  98e6d53f302445f3, which is the hash after the relaunch script was added and before the finalize.sh edit). No running
  job uses either changed file. Running jobs on older code: 4B GSM8K cells (51851eef538a9e8e) and 2B GSM8K kv4/s8/s8ef
  and trace-4b (44d8077793e48a89). Their routes (run_gsm8k.py, trace_nll.py, env.sh) are unchanged, so their results
  stay valid.
- Fact noted, not a change: the 4B jobs were launched with code rev 51851eef538a9e8e and the GPU 4 set with
  44d8077793e48a89. exec_1 changed code between those two launch groups.

## Calls
- 2026-12-08/09 exec_1: cloned both repos to /SSD/actquant_rloop/E-0054, ported (one dataset id), wrote code/, sanity +
  smoke (rerun of the trace part after the STEPQuant CPU-fit stall), known-answer contrast, launched the 11 registered
  jobs on GPUs 3/4. Files changed: experiments/E-0054/{report.md, jobs.jsonl, code/*, results/smoke/*, results/logs/*};
  outside the project root: /SSD/actquant_rloop/E-0054/hybridquant/{scripts/run_niah.py, src/hybridquant/data.py}
  (port patch; clone only).
- 2026-12-09 exec_2: diagnosed the E-0054-niah-pace-4b OOM (shared GPU 3), relaunched it as E-0054-niah-pace-4b-r2
  on GPU 1 (done, rc 0), and pointed finalize.sh at the r2 id. Files changed: experiments/E-0054/{report.md,
  jobs.jsonl, code/relaunch_niah_pace_4b_r2.sh (new), code/finalize.sh, results/logs/E-0054-niah-pace-4b-r2.log,
  results/pace/4b.jsonl}. Nothing outside E-0054.

## Fix round exec_3 (2026-12-09; audit_1 findings)
**Status: running.** Waiting only for the two joint-arm GSM8K jobs (below); everything else is done. After they end, run
`bash experiments/E-0054/code/finalize.sh` (it now requires all 15 run ids) and the final acceptance table is regenerated.
Current `results/acceptance.md` was regenerated by `finalize.py` with the joint rows still partial (n < 200).

1. **GSM8K labels.** The 4B 0.610 `s8ef` row is relabelled "state-only S8 + error feedback, BF16 KV (the paper's
   state-only arm)" and is compared only to the published 0.600 of that arm (inside [0.532, 0.668]). The registered joint arm
   KV4/S8 + feedback had no observations; it is now running on GPU 4 (200 problems each, 4B and 2B; configs
   code/configs/gsm8k_{4b,2b}_joint.yaml = `kv_bits 4, state_bits 8, error_feedback true`, otherwise the published settings).
   The paper reports no joint GSM8K value, so its row is "new, unscored" with no reproduction verdict. Runs:
   `E-0054-gsm8k-4b-joint` (pid 124526), `E-0054-gsm8k-2b-joint` (pid 124540), host 163f1ef530de, GPU 4. Progress at the
   end of this call: 4B 24/200, 2B 40/200 problems (about 1 batch of 8 per ~8 min with 4 jobs sharing GPU 4; expect ~3 h).
2. **PACE published configuration.** Source: PACE Table 2 (arXiv 2610.29545 section 7.3): WikiText-103, 32,768-token
   windows, Qwen3.5-4B; full precision PPL 7.713, "head allocation, key axis" (= PACE-4/8) 7.687 at 6.44 resident bits with an
   **int8 decode buffer**. The local `pace48()` preset (buffer int4 keys, full-precision values, 6.80 b) is the paper's 6.82-b
   mixed-buffer variant (Table 3), not that cell. The published cell is `Schedule(prefill=256, decode=8, buffer_bits=8,
   buffer='kv', buffer_in_prefill=True)` on `pace48()`; statequant reports 6.4375 resident bits for it on 4B (formula).
   The paper gives no window count, stride, offset or text join; code/pace_ppl2.py runs the protocol variants below.
   (WikiText-103 test = WikiText-2 test text, the only copy cached offline; 32K windows without overlap.)

   | model | protocol (calibration = first 8x2048 tokens; windows start after them unless noted) | BF16 control | published | PACE-4/8 int8 buffer | published | PACE local int4-key buffer |
   |---|---|---|---|---|---|---|
   | 4B | pages joined with "\n", 8 windows (the earlier exec_1 protocol) | 9.370 | 7.713 | 10.239 | 7.687 | 8.751 (exec_1) |
   | 4B | joined with "\n", windows from token 0, 9 windows | 9.106 | 7.713 | 9.724 | 7.687 | - |
   | 4B | joined with "\n\n", 8 windows | 8.433 | 7.713 | not run | 7.687 | - |
   | 4B | **pages concatenated with no separator, 8 windows** | **7.717 (+0.05 %, inside 2 %)** | 7.713 | **8.016 (+4.3 %, outside [7.533, 7.841])** | 7.687 | 7.715 |
   | 2B (new) | "\n" join, 8 windows | 10.132 | - | 10.217 (6.69 b) | - | 10.673 (exec_1) |
   | 2B (new) | no separator, 8 windows | 9.549 | - | 9.650 (6.69 b) | - | - |

   Facts: the BF16 control matches the paper only when the text is concatenated without separator (7.717 vs 7.713); the
   "\n" join of exec_1 gave 9.370 (+21 %). Under the matching protocol PACE-4/8 with the published int8 buffer is 8.016,
   +3.9 % above the BF16 control (paper: 0.3 % below it) and 4.3 % above 7.687: **not reproduced** (the local int4-key-buffer
   preset is 7.715, equal to the control). The cause of the remaining gap is not identified: the container runs the PyTorch
   reference GDN path, not the fla kernels of the paper, and the paper gives no window count; no other cause was tested.
   The earlier 8.751 vs 7.687 comparison compared a different configuration on a different protocol and is withdrawn from the
   acceptance table (its row now reads "not compared").
3. **Bytes.** Every resident-byte and resident-bit value (metrics.json `bytes_at_T*`, `resident_bits_*`, `state_bytes`,
   acceptance table) is a packing-formula estimate (codes + scales + buffers from the format's bit layout), not measured
   residency; finalize.py writes that label (`basis`, `bytes_basis`, `bytes_label`) next to each value.

Run ids added: `E-0054-pace-pub-4b` (done, rc 0), `E-0054-pace-pub-2b` (done), `E-0054-pace-pub2-2b` (done),
`E-0054-pace-pub2-4b` (done), all GPU 4; results in results/pace_pub/{4b,2b,4b_int4buf}.jsonl (per-window rows + summaries).
Code hash after exec_3: `ff2301a4ceda4a08` (the joint jobs launched on the hash at launch time, which differs only by finalize.py/finalize.sh edits).

## Breakdown and outputs (full run; results/acceptance.md, metrics.json; audit pending)
Result (PI, 12-09): HybridQuant reproduces on Qwen3.5-4B — GSM8K fp 0.585 / kv4 0.580 / s8 0.380 / s8ef 0.610 (n 200,
all inside the published intervals), NIAH 16K KV2 0.96 vs 0.92 (n 50). PACE-4/8 32K PPL does NOT reproduce on 4B
(8.751 vs published 7.687, +13.8%, outside [7.533, 7.841]); its published numbers are not used and our port is the
comparator only with this gap stated. StateQuant arms (GGA@4, STEPQuant@4) on 4B trace NLL vs E-0049 GGA@4: +0.0068
[0.0059, 0.0078] and +0.0289 [0.0263, 0.0315]. 2B (no published values, new): GSM8K fp 0.325, kv4 0.270 (-5.5 pp),
s8 0.115 (state rounding without EF collapses), s8ef 0.290; NIAH 16K KV2 0.66 (4B 0.96): 2B is far more KV-fragile.

| baseline | model | published | ours | n | accept interval | reproduced | note |
|---|---|---|---|---|---|---|---|
| HybridQuant GSM8K fp | 4b | 0.6 | 0.5850 | 200 | [0.532, 0.668] | True |  |
| HybridQuant GSM8K kv4 | 4b | 0.595 | 0.5800 | 200 | [0.527, 0.663] | True |  |
| HybridQuant GSM8K s8 | 4b | 0.345 | 0.3800 | 200 | [0.279, 0.411] | True |  |
| HybridQuant GSM8K s8ef | 4b | 0.6 | 0.6100 | 200 | [0.532, 0.668] | True |  |
| HybridQuant GSM8K fp | 2b | - | 0.3250 | 200 | - | None | no published 2B value |
| HybridQuant GSM8K kv4 | 2b | - | 0.2700 | 200 | - | None | no published 2B value |
| HybridQuant GSM8K s8 | 2b | - | 0.1150 | 200 | - | None | no published 2B value |
| HybridQuant GSM8K s8ef | 2b | - | 0.2900 | 200 | - | None | no published 2B value |
| HybridQuant NIAH 16K KV2 | 4b | 0.92 | 0.9600 | 50 | [0.845, 0.995] | True |  |
| HybridQuant NIAH 16K KV2 | 2b | - | 0.6600 | 50 | - | None | no published 2B value |
| PACE-4/8 32K PPL | 4b | 7.687 | 8.7509 | 8 | [7.533, 7.841] | False |  |
| PACE-4/8 32K PPL | 2b | - | 10.6734 | 8 | - | None | no published 2B value |
| StateQuant gga4 trace NLL vs E-0049 GGA@4 | 4b | - | 0.1660 | 50 | - | None | {"mean": 0.006819818913936615, "n": 50, "ci95": [0.005912159267812967, 0.007834928222000598]} |
| StateQuant stepquant4 trace NLL vs E-0049 GGA@4 | 4b | - | 0.1880 | 50 | - | None | {"mean": 0.028914035856723787, "n": 50, "ci95": [0.026327948927879333, 0.031485175214707846]} |

### Superseded rows (exec_3)
The PACE 32K rows in the table above (8.7509 vs 7.687, False) and the s8ef label are superseded by the Fix round
exec_3 section and by results/acceptance.md, which is regenerated.

## Deviations from the prereg
- Trace NLL: E-0049 scored with one full-sequence forward and its own per-token write-back; here the same tokens go
  through the cache one decode call per token under statequant's apply (the published method's path). FP parity on
  item 0 over 256 tokens: ours 0.12656 vs E-0049 0.12565. Calibration of GGA as its docstring (32 x 2048 WikiText-2
  train); STEPQuant uses the same 32 x 2048 tokens (the repo gives no STEPQuant calibration set). STEPQuant preset
  `stepquant4` rounds every state write including prompt tokens; GGA rounds at the prompt end and every decoded token.
- NIAH: only the 16K context and the fp / KV2 cells of the published config are run (the registered arm is KV2 16K).
- PACE 32K PPL: protocol written here (no repo script), see above; does not change the arm.
- GSM8K: batch 8 as published; 4 cells share one GPU (results do not depend on co-location; sampling RNG is seeded
  per batch by the repo).
- GPU type differs from the papers (RTX PRO 6000 Blackwell vs A100), and the GDN path is the PyTorch reference, not fla.

- 2026-12-09 exec_3: fix round after audit_1: relabelled the s8ef / joint arms, launched the joint KV4/S8+EF GSM8K cells
  (4B, 2B), ran the PACE published configuration under protocol variants (4B, 2B), labelled bytes as formula estimates.
  Files changed: experiments/E-0054/{report.md, jobs.jsonl, code/finalize.py, code/finalize.sh, code/pace_ppl2.py (new),
  code/configs/gsm8k_{4b,2b}_joint.yaml (new), results/acceptance.md, results/metrics.json, results/per_unit.jsonl,
  results/outputs.jsonl, results/pace_pub/*, results/logs/E-0054-{pace-pub-4b,pace-pub-2b,pace-pub2-2b,pace-pub2-4b,gsm8k-4b-joint,gsm8k-2b-joint}.log,
  results/gsm8k/{4b,2b}_joint.jsonl (still being written)}. Nothing outside E-0054.

## Problems / what a fix round needs
- exec_2: E-0054-niah-pace-4b failed with an OOM on shared GPU 3. It is superseded by E-0054-niah-pace-4b-r2 (done);
  see the exec_2 section. Still running: the GSM8K cells and trace-4b (not touched).
- A smoke job (E-0054-smoke-4b) ended rc 14 by my kill of its stalled STEPQuant CPU fit; fixed and re-smoked
  (E-0054-smoke-trace-4b rc 0).
- GPU 4 was briefly taken by E-0055's smoke while my smoke ended; the 2B / trace jobs were launched after it was free
  again (0 MiB).

## Cleanup
- exec_3: deleted two scratchpad files (pace.txt, q.jsonl, < 1 MB: the paper text and a 4096-token test output). Left the
  two joint GSM8K jobs running on GPU 4 (pids 124526, 124540) and /SSD/actquant_rloop/E-0054 clones they import.
- exec_2: no temporary files created; nothing deleted. The failed log results/logs/E-0054-niah-pace-4b.log is kept (it
  is the evidence for the fix).
- Deleted: scratchpad known-answer folder (/tmp/claude-0/…/scratchpad/ka54, < 1 MB). No other temporary files created.
- Left on purpose: /SSD/actquant_rloop/E-0054 (58 MB, the two repo clones; the running jobs import them; delete after
  finalize); results/smoke/trace_killed_4b.{jsonl.txt,log} (cited in smoke.md); all logs, smoke outputs and jobs.jsonl.
