status: ready        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0057

The code is written and the sanity tests and smoke pass, so the experiment is ready for the Codex pre-launch check.
The full run has **not** been launched; `bash code/launch.sh` starts it.

- Code hash: `5fb91463554e395ca6a3cb72d238a2f1f38e0f8edb74c5bd02fe66be67cf3d46`.
- The smoke ran on code_rev `8dc6baacf5e921a7`. That is the same code without `launch.sh` / `finalize.sh`, which were
  written afterwards; results/smoke/smoke.md shows the check.

## Milestones
- [x] code written. All files are in code/:
  - `common57.py`: generator, locked answer rule, chunked / batched ingestion prefill, runner pieces
  - `manifest.py`: locked manifest and overlap check
  - `run57.py`: runner, one length
  - `sanity.py`
  - `aggregate.py`: per_unit, outputs, registered_verdict, summary
  - `e47_ref.py`: copy of E-0047's common.py, with only the search_tf5 path changed
  - `launch_one.sh`, `launch.sh`, `finalize.sh`
- [x] manifest written: results/manifest.jsonl (sha256 `c4f07b44…67ef`) and results/manifest_check.json.
  - 400 prompts: 200 at 8K (7,416–8,049 context tokens) and 200 at 32K (31,941–32,629).
  - 64 records each, seed 57057.
  - Gold position, first / middle / last third: 67/66/67 at 8K and 72/65/63 at 32K.
  - Single-token words under the 2B tokenizer: 115 adjectives and 79 animals.
  - Overlap with E-0047's 264 prompts, regenerated with its own generator and the 4B tokenizer: 0 text-hash overlaps and 0 shared record keys.
- [x] sanity test: all pass (results/smoke/sanity.json; table in results/smoke/smoke.md).
  - fp parity vs the stock model under the same calls: max |d| = 0.0 on 4/4.
  - s3_dec vs E-0047's implementation: state and logits identical on 4/4.
  - 8-bit ingestion matches the fp answer on 19/20 (gate ≥ 19).
  - Answer-rule fixtures: 10/10.
  - Known-answer count bootstrap: net 25, endpoints [16, 34].
- [x] smoke through the production scorer: 1 prompt per length × 6 arms. per_unit.jsonl is written.
  - `score.py --results results/smoke`: every win / kill row has a value, problems [].
  - Known-answer contrast via score.py: +0.125 on the constructed data, as the formula predicts.
- [ ] full run launched. This is left to the PI after the pre-launch check: `bash code/launch.sh` starts two jobs.
  - E-0057-full-8k on GPU 1 and E-0057-full-32k on GPU 6.
  - Projected 0.9 h and 2.5 h, about 3.4 GPU-h against the ≤ 6 budget.
  - Afterwards: `bash code/finalize.sh`, then `python scripts/score.py experiments/E-0057 --out experiments/E-0057/verdict.json`.
- [ ] done

## How the arms are implemented
- Model: Qwen3.5-2B, BF16, sdpa.
  - 24 layers: 18 GDN layers with recurrent state [16, 128, 128], and 6 full-attention layers (3, 7, 11, 15, 19, 23).
  - Both the stack's GDN and conv paths run on the torch reference implementation.
- Every arm prefills the context in **64-token forward calls**. It then feeds the question token by token and decodes
  greedily, up to EOS, any token whose text contains a newline, or 64 tokens.
- The scored answer is the generated text up to the newline. The locked rule is in `common57.classify`; splice is
  recorded as a subtype of malformed.
- Per arm:
  - **fp**: B=1 chunked prefill, no quantization.
  - **s3_dec**: a copy of the fp cache, then E-0047's `HybridQ.snapshot` (3-bit state, groups of 128 along the key dim),
    then writeback after every later single-token call. This is E-0047's regime and its code path; sanity shows it is identical.
  - **kv2**: a copy of the fp cache, then KIVI 2-bit K/V on the 6 attention layers (G = R = 32), applied at the snapshot
    and after every call. State stays BF16/FP.
  - **s4_ing / s3_ing / s2_ing**: the same 64-token chunks. After **every** chunk, the last (shorter) chunk included, each
    layer's state is rounded (`fq_state`, the same quantizer as HybridQ). Then the question and decode run with writeback
    after every call (HybridQ.step).
- No file of search_tf5 was changed. Ingestion writeback calls the existing quantizer from the experiment's own code
  (`common57.batched_ingest`).
- Recorded per prompt and arm in results/outputs.jsonl (after finalize):
  - generated ids and raw text, scored answer, n_gen, stop token
  - failure type and subtype, parsed record, document-order rank and rank distance to gold
  - gold record position third
  - first-answer-token signals: record margin, gold first-token log-prob, top-5 ids and log-probs
  - per-layer rounding error at the last rounding, and per-layer accumulated state drift vs the FP state at the end of prefill

## Breakdown and outputs
Only the smoke exists so far: 1 prompt per length, so these are no result. They show the outputs being recorded.
Tables are in results/smoke/summary.md. Examples, quoted from results/smoke/outputs.jsonl:
- **fp** at 8K, s57057-0, gold "sunny wolf": `" sunny wolf."`. Stopped on <|im_end|>; margin 9.0; gold first-token log-prob −0.00.
- **kv2** at 32K, s57057-1, gold "fresh bee": `" fresh bee."`. Margin 5.81 (fp 9.5); gold first-token log-prob −0.03.
- **s3_dec** at 8K, s57057-0: `' "proud owl".'` is wrong_record (rank distance −2 or −3). Margin −1.38; gold log-prob −6.54;
  state rounding error at the snapshot, median over layers, 0.36.
- **s3_dec** at 32K, s57057-1: `" **GULI 207ZD ( **ZDZDZDZ  **value** **0O7O7O7"` is malformed. 32 tokens, newline stop; margin −2.88.
- **s3_ing** at 32K, s57057-1: `" 20125:20202 "` is malformed. Margin −4.74; median per-layer drift vs FP state 1.07.
- **s4_ing** at 8K, s57057-0: `" not explicitly stated in the text."` is malformed. Margin −7.38; median drift 1.04.
- **s2_ing** at 32K, s57057-1: 57 tokens of mixed symbols and word pieces, malformed. Median drift 1.49; mean drift over
  layers 7e14, i.e. the state grows without bound in some layers.

Two smoke observations to recheck in the full run (facts, n = 1):
- The 4-, 3- and 2-bit ingestion arms all gave malformed text.
- Accumulated state drift was ≈ 1 or more at 4 bits and below.
- At 8 bits (sanity, 20 prompts) drift was 0.13–0.16 and answers were preserved on 19/20.

## Deviations from the prereg
1. **Batched ingestion prefill.**
   - Registered: not specified.
   - Ran: the three ingestion arms prefill as one B=3 batch, one row per arm, with the same 64-token chunks and each row
     rounded with its own bits. fp, which s3_dec and kv2 copy, prefills at B=1.
   - Why: B=1 per arm projected about 7.4 GPU-h, over the 6 GPU-h budget. A B=3 call costs 1.05× a B=1 call.
   - Effect: batching changes only bf16 kernel numerics. FP B=3 row vs B=1 gives max |d logits| 0.22–0.28 with the same
     argmax on 4/4. The 8-bit ingestion gate (19/20) was measured on this batched path.
   - It adds this numeric difference to the ingestion arms in the win / kill rows (s3_ing vs fp) and in the s3_ing − s3_dec
     increment. The two arms still share chunking, question processing and decode.
2. **Question processing.**
   - Registered: "identical chunking, question processing and decode in both arms".
   - Ran: the question is fed token by token in every arm, as E-0047 did. Ingestion rounding uses 64-token chunks for the
     context only.
   - This holds the question path equal across arms; nothing else is changed.
3. **Stop tokens.** EOS covers `<|endoftext|>` (248044) and `<|im_end|>` (248046), plus every vocabulary token whose
   decoded text contains a newline.
4. **per_unit `by` holds length and gold-position third only.** These are the unit-level factors. Failure type, splice
   and the wrong-record rank distance are outcomes of each (unit, arm). They are reported per cell by aggregate.py
   (summary.json / summary.md) rather than as `by` levels, because one unit takes different levels in different arms.

## Problems / what a fix round needs
- The 8-bit ingestion sanity passed exactly at its gate (19/20). The one miss, s57057-36, had an 8-bit margin of −0.125
  (a near-tie).

## Calls
- 2026-12-09 exec_1:
  - Wrote all code and the locked manifest.
  - Ran the sanity job E-0057-sanity (GPU 1, rc 0) and the smoke job E-0057-smoke (GPU 6, rc 0).
  - Ran aggregate.py and score.py on the smoke and on the known-answer set.
  - Wrote launch.sh and finalize.sh.
  - Files changed: only inside experiments/E-0057/ (code/*, results/{manifest.jsonl, manifest.sha256,
    manifest_check.json, logs/, smoke/}, jobs.jsonl, report.md). Nothing outside the experiment was changed, including search_tf5.

## Cleanup
- Deleted: scratch runs in the session scratchpad (one-prompt try run, probe logs; < 1 MB) and code/__pycache__.
- Left on purpose:
  - results/smoke/: smoke.md, sanity.json, raw rows, per_unit / outputs / summary, the known/ contrast set and score
    outputs. The audit reads these.
  - results/manifest*: the locked manifest the full run checks.
  - results/logs/: the manifest, sanity and smoke logs.
- No background processes remain (both jobs exited, rc 0).
