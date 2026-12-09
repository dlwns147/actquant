status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0057

exec_3 fixed both launch_2 issues in code/common57.py. The answer match now keeps case and internal whitespace, and
scored_text keeps a non-stop special token that appears inside an answer. Sanity (with new fixtures) and smoke were re-run on the new
code. Both pass, so the experiment is ready for the pre-launch check. The full run has **not** been launched;
`bash code/launch.sh` starts it.

- Code hash: `9f3782ac18686653c19fde12110f7c23b2c02242c0e9cd221a3f5456bb915b79`.
  - The sanity and smoke jobs (E-0057-sanity4, E-0057-smoke4) ran on code_rev `9f3782ac18686653`, the same code.
- Runtime projection at B=1 everywhere (from the smoke):
  - 8K: 23.9 s per prompt, so 200 prompts ≈ 1.33 h on GPU 1.
  - 32K: 74.6 s per prompt, so 200 prompts ≈ 4.14 h on GPU 6.
  - Total ≈ **5.5 GPU-h** against the ≤ 6 GPU-h budget. This is one prompt per length, so the total can differ by some percent.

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
- [x] sanity test: all pass (results/smoke/sanity.json; table in results/smoke/smoke.md). Re-run in exec_3 as E-0057-sanity4.
  - fp parity vs the stock model under the same calls: max |d| = 0.0 on 4/4.
  - s3_dec vs E-0047's implementation: state and logits identical on 4/4.
  - 8-bit ingestion matches the fp answer on 19/20 (gate ≥ 19), now at B=1.
  - New: the B=1 ingestion path with no rounding gives a state identical to fp (max |d| = 0 on 4/4).
  - Answer-rule fixtures: 12/12. New in exec_3: 'Silver Falcon' vs gold 'silver falcon' → malformed, the capitalized
    distractor 'Golden Tiger.' → malformed, and 'silver  falcon' (double space) → malformed.
  - New in exec_3: scored_text token fixtures 5/5. A terminal <|im_end|> is dropped. ' silver' + <|vision_start|> + ' falcon' scores as
    ' silver<|vision_start|> falcon' → malformed.
  - Known-answer count bootstrap: net 25, endpoints [16, 34].
- [x] smoke through the production scorer: 1 prompt per length × 6 arms. per_unit.jsonl is written. Re-run in exec_3 as E-0057-smoke4.
  - smoke4 rows are the same as smoke3's on all 12 rows (ftype, answer, stop, margin).
  - `score.py --results results/smoke`: every win / kill row has a value, problems []. Overall verdict **hold**:
    the kill row is met, but only 1 of 200 pairs is present.
  - Known-answer contrast via score.py: +0.125 on the constructed data, as the formula predicts.
- [ ] full run launched. This is left to the PI after the pre-launch check: `bash code/launch.sh` starts two jobs.
  - E-0057-full-8k on GPU 1 and E-0057-full-32k on GPU 6.
  - Projected 1.33 h and 4.14 h, about 5.5 GPU-h against the ≤ 6 budget.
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
  - **s4_ing / s3_ing / s2_ing**: each arm runs its own B=1 prefill (since exec_2) with the same 64-token chunks. After **every** chunk, the last (shorter) chunk included, each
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
- Ingestion arms, exec_2 smoke at B=1:
  - **s3_ing** at 32K, s57057-1: `" the natural history of the two form of our central form ..."` is malformed. It hit the
    64-token cap. Margin −0.72; median per-layer drift vs the FP state 1.42; mean 165.
  - **s3_ing** at 8K: `" **"` is malformed (2 tokens, EOS). Margin −6.72; median drift 1.18.
  - **s4_ing** at 8K, s57057-0: `" the value of record Z9TECP08 , which is the value of record"` is malformed (cap). Margin −4.25; median drift 0.96.
  - **s4_ing** at 32K: `" 0070000…"` is malformed (46 tokens). Margin −2.12; median drift 1.03.
  - **s2_ing** at 8K: 21 tokens of backslashes and symbols, malformed. Median drift 2.09; mean 2.6e3.
  - **s2_ing** at 32K: `"2 "` is malformed. Median drift 2.84; mean 2.6e13, so the state grows without bound in some layers.
  - exec_1's B=3 texts differed, but every one of them was malformed too.

Two smoke observations to recheck in the full run (facts, n = 1):
- The 4-, 3- and 2-bit ingestion arms all gave malformed text.
- Accumulated state drift was ≈ 1 or more at 4 bits and below.
- At 8 bits (sanity, 20 prompts) drift was 0.13–0.16 and answers were preserved on 19/20. This held at both B=3 (exec_1) and B=1 (exec_2).

## Deviations from the prereg
1. **Prefill batch size** (exec_1's B=3 deviation was removed in exec_2).
   - Every arm now prefills at B=1.
   - fp's prefill is computed once per prompt and copied for s3_dec and kv2; each ingestion arm runs its own.
   - The measured cost is 5.5 GPU-h, inside the budget. exec_1's 7.4 GPU-h estimate assumed a separate prefill for every arm.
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
  (a near-tie). The result is the same at B=1 and B=3.
- The runtime headroom is small: 5.5 of 6 GPU-h.

## Calls
- 2026-12-09 exec_1:
  - Wrote all code and the locked manifest.
  - Ran the sanity job E-0057-sanity (GPU 1, rc 0) and the smoke job E-0057-smoke (GPU 6, rc 0).
  - Ran aggregate.py and score.py on the smoke and on the known-answer set.
  - Wrote launch.sh and finalize.sh.
  - Files changed: only inside experiments/E-0057/ (code/*, results/{manifest.jsonl, manifest.sha256,
    manifest_check.json, logs/, smoke/}, jobs.jsonl, report.md). Nothing outside the experiment was changed, including search_tf5.

- 2026-12-09 exec_2 (fix round after launch_1):
  - run57.py: every ingestion arm now prefills at B=1.
  - sanity.py: the 8-bit gate runs at B=1, and a B=1 no-rounding parity check was added.
  - Jobs run:
    - E-0057-sanity2: rc 1, an unpacking bug in the new parity check, then fixed.
    - E-0057-smoke2: rc 0, superseded.
    - E-0057-sanity3: rc 0.
    - E-0057-smoke3: rc 0.
  - Re-ran aggregate.py and score.py on the smoke, and score.py on the known-answer set.
  - Rewrote results/smoke/smoke.md: new hash, overall HOLD, runtime projection.
  - Files changed (all inside experiments/E-0057/): code/run57.py, code/sanity.py, results/smoke/*, results/logs/
    (sanity2/3, smoke2/3), jobs.jsonl, report.md.

- 2026-12-09 exec_3 (fix round after launch_2):
  - common57.py: norm_answer strips allowed punctuation / whitespace at the ends only (no lowercasing, no whitespace
    collapsing); classify matches values without lowercasing; scored_text drops a terminal EOS and decodes with
    skip_special_tokens=False, then cuts at the first newline (new helper eos_ids).
  - sanity.py: the capitalization fixture now expects malformed. Added a capitalized distractor case and a double-space
    case. Added test 1b, the token-level scored_text fixtures, including a non-stop special token inside an answer.
  - Jobs: E-0057-sanity4 (GPU 1, rc 0) and E-0057-smoke4 (GPU 6, rc 0). Re-ran aggregate.py and score.py on the smoke
    (hold, problems []) and score.py on the known-answer set (0.125, promote).
  - Files changed (all inside experiments/E-0057/): code/common57.py, code/sanity.py, results/smoke/{raw, per_unit.jsonl,
    outputs.jsonl, summary.*, registered_verdict.json, aggregate.log, score.json, known/score.json, sanity.json,
    smoke.md}, results/logs/E-0057-{sanity4,smoke4}.log, jobs.jsonl, report.md.

## Cleanup
- exec_3:
  - Deleted: smoke3's raw rows, which smoke4 regenerated (< 50 KB), and code/__pycache__.
  - Kept: the sanity3 / smoke3 logs, which jobs.jsonl and smoke.md cite.
  - No background processes remain. Both jobs exited with rc 0.
- exec_2:
  - Deleted: exec_1's smoke outputs (results/smoke/raw, per_unit, outputs, summary, registered_verdict, score, aggregate.log;
    < 100 KB), the smoke2 raw rows (same as smoke3), and code/__pycache__.
  - Kept: the sanity2 / smoke2 logs, cited in smoke.md and jobs.jsonl.
  - No background processes remain; all four jobs exited.
- Deleted: scratch runs in the session scratchpad (one-prompt try run, probe logs; < 1 MB) and code/__pycache__.
- Left on purpose:
  - results/smoke/: smoke.md, sanity.json, raw rows, per_unit / outputs / summary, the known/ contrast set and score
    outputs. The audit reads these.
  - results/manifest*: the locked manifest the full run checks.
  - results/logs/: the manifest, sanity and smoke logs.
- No background processes remain (both jobs exited, rc 0).
