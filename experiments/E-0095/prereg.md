# E-0095 — is the long-thinking harm of our AWQ clipping a hybrid property or a Qwen3.5-4B property?

**In plain words:** On Qwen3.5-4B (hybrid), our AWQ (asymmetric clipping) lost about 10 points on 16K thinking against
AWQ-only, almost all from unfinished thinking, while short answers showed no difference (E-0086). The user asks whether
this happens only on hybrids or only on that model. We repeat the same contrast on a second hybrid of the same family
(Qwen3.5-2B) and on dense models of matched size and family (Qwen3-4B, Qwen3-1.7B), weights only.

- Type: discriminative (user question, 2026-12-10 22:00 KST: "hybrid 에서만 그런건지 그모델만 그런건지 확인해봐")
- Target claims: C-0162 (new, scoped by review_1): "on the tested panel (Qwen3.5-4B / 2B hybrids, Qwen3-4B / 1.7B
  dense; weights only; GSM8K think 16K), the clipping harm recurs on both Qwen3.5 checkpoints and on neither Qwen3".
  Architecture (Gated DeltaNet) attribution is NOT claimed: model generation, training and runner coincide with it.
- Code change: small (E-0086 builds for new models; dense runner on engine93 fp KV)
- Depends on: none
- Size: all 300 of E-0076's GSM8K items per model x arm (review_1 issue 4), cut only by the timing rule below; E-0086's 4B clip effect was
  -.097 with a 95% interval half-width ~.047 at n = 300, so n = 200 gives ~.057: an effect of the 4B size is resolved,
  an effect under .05 is not (said in the predictions).
- Inputs: /SSD/huggingface/Qwen/{Qwen3-4B, Qwen3-1.7B, Qwen3.5-2B}, /SSD/actquant_rloop/models/Qwen/Qwen3.5-4B, GSM8K,
  pile-val calibration (as E-0086), experiments/E-0086/code (awqclip76.py builds, gsm76.py scorer), E-0093 engine93
  (dense fp-KV mode).
- Question: Does our AWQ (asymmetric clipping, q/k-type projections unclipped) lose >= 5 points against AWQ-only on
  16K thinking in both hybrids and in neither dense model?

## Arms (per model; weights only: KV and state BF16, so only the weight recipe changes)
0. BF16.  1. AWQ-only (baseline: AWQ scale search, no clipping).  2. Our AWQ (AWQ scale + asymmetric clip search,
q_proj / k_proj and the GDN fused in_proj_qkv unclipped, exactly E-0086's w4-awqclipstd rule). W4 g128 asym.
Models: Qwen3.5-4B (hybrid, rerun weights-only), Qwen3.5-2B (hybrid), Qwen3-4B (dense), Qwen3-1.7B (dense).
Endpoints: thinking, sampled as E-0086 (same temperature / top-p / seeds), cap 16K; non-thinking greedy 1K as the
short-answer control (expected no difference).

## Machine-readable predictions (mirror the point thresholds only; the decision table below governs)
```predictions
- claim: C-0162
  role: win
  metric: acc_think
  group: qwen35_2b/ours
  vs: qwen35_2b/awqonly
  direction: below
  threshold: -0.05
  why: "the second hybrid shows the clip harm too"
- claim: C-0162
  role: kill
  metric: acc_think
  group: qwen3_4b/ours
  vs: qwen3_4b/awqonly
  direction: below
  threshold: -0.05
  why: "the dense 4B shows the same harm"
```

## Decision table (one table for prose and machine; paired bootstrap 95% intervals on valid item pairs, ours - awqonly)
Per model: HARM = point <= -0.05 AND upper bound < -0.02 (inclusive point, strict bound). NO HARM = lower bound > -0.05.
Else UNRESOLVED.
| outcome | reading |
|---|---|
| 2B HARM | rejects "4B-only" (recurrence on a second Qwen3.5 checkpoint) |
| any dense HARM | rejects "Qwen3.5-only" for this recipe (counterexample kept even if other cells are missing) |
| 4B HARM and 2B, 3-4B, 1.7B all NO HARM | "4B-specific" on this panel (needs all three explicit NO HARM) |
| both hybrids HARM and both dense NO HARM | C-0162 supported (panel pattern, not architecture) |
| both dense HARM | clipping hurts long thinking on dense Qwen3 too; E-0085 / E-0089 configurations are NOT inferred, only flagged |
| anything else | per-model results, UNRESOLVED cells named; no pooling |
If the timing pilot shows the dense NO HARM intervals cannot clear -0.05 at the affordable n (from the pilot's
discordance and n), the lock note says so before the full run and only the counterexample rows (2B HARM, dense HARM)
are decisive.
- Never by the average alone: per model, the split cap_open_think / wrong answer / correct, tokens mean / median,
  margin and entropy medians (as E-0086), and 5 read examples per model where ours capped and awq-only finished.
- Mechanism hint: a per-module-group clip ablation is NOT run here; it is the next question if both hybrids show HARM.

## Sanity (independent of the outcome; review_1 issue 2)
- Build check: clip on / off count per module type printed and matched to the rule; AWQ-only has 0 clipped linears;
  the two W4 builds differ exactly in the clipped tensors.
- Runner check: active KV and state dtypes are BF16 (logged); one finished and one capped thinking completion scored
  correctly per runner; paired items and seeds identical across arms.
- The Qwen3.5-4B weights-only cell gets the same HARM / NO HARM predicates. NO HARM there = the E-0086 effect did not
  transfer from KV4 + PACE48 to weights-only inference, reported as such (not UNRESOLVED by fiat).

## Cost
Dense models on engine93 (fp KV, batch-invariant, batched); hybrids on the E-0086 runner (KV / state BF16). The 8
first items per cell are timed; n is cut (same for all arms of a model) if the projection exceeds 20 GPU-h.

## Review log
- review_1: 1 accepted (claim scoped to the tested panel, no architecture claim); 2 accepted (sanity independent of
  the outcome; 4B NO HARM reported as failed transfer); 3 accepted (one decision table, explicit NO HARM for
  specificity, counterexamples kept); 4 accepted (n = 300, pilot-based feasibility of dense NO HARM stated before the
  full run).
- Reviewed: review_1 (fixes applied as specified; locked), sha256 33519b15e4de8293bf8151059653dd76d6a6ad7959ecd12b904b610fc9c8f4e1
