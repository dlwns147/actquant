# E-0095 — is the long-thinking harm of our AWQ clipping a hybrid property or a Qwen3.5-4B property?

**In plain words:** On Qwen3.5-4B (hybrid), our AWQ (asymmetric clipping) lost about 10 points on 16K thinking against
AWQ-only, almost all from unfinished thinking, while short answers showed no difference (E-0086). The user asks whether
this happens only on hybrids or only on that model. We repeat the same contrast on a second hybrid of the same family
(Qwen3.5-2B) and on dense models of matched size and family (Qwen3-4B, Qwen3-1.7B), weights only.

- Type: discriminative (user question, 2026-12-10 22:00 KST: "hybrid 에서만 그런건지 그모델만 그런건지 확인해봐")
- Target claims: C-0162 (new): "the clipping harm on long thinking is a hybrid (Gated DeltaNet) property"
- Code change: small (E-0086 builds for new models; dense runner on engine93 fp KV)
- Depends on: none
- Size: 200 GSM8K items (E-0076's 300, first 200 of seed 95001's order) per model x arm; E-0086's 4B clip effect was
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

## Machine-readable predictions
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
  role: win
  metric: acc_think
  group: qwen3_4b/ours
  vs: qwen3_4b/awqonly
  direction: above
  threshold: -0.02
  why: "the size- and family-matched dense model does not"
- claim: C-0162
  role: kill
  metric: acc_think
  group: qwen3_4b/ours
  vs: qwen3_4b/awqonly
  direction: below
  threshold: -0.05
  why: "the dense 4B shows the same harm: not a hybrid property"
```

## Decision rules (per model; paired bootstrap 95% intervals on ours - awqonly, thinking)
- HARM at a model: upper bound < -0.02 and point <= -0.05. NO HARM: lower bound > -0.05. Else UNRESOLVED.
- Reading: HARM on both hybrids and NO HARM on both dense -> hybrid property (C-0162 supported). HARM on 3.5-4B only ->
  model-specific. HARM on all -> clipping hurts long thinking in general (dense too; then E-0085 / E-0089 dense numbers
  carry it). Mixed -> reported per model, no pooling.
- Never by the average alone: per model, the split cap_open_think / wrong answer / correct, tokens mean / median,
  margin and entropy medians (as E-0086), and 5 read examples per model where ours capped and awq-only finished.
- Mechanism hint (reported, not a verdict): on the hybrids, a third build clipping only the GDN-layer linears vs only the
  full-attention + MLP linears is NOT run here; if C-0162 holds it is the next question.

## Sanity
- Build check: clip on / off count per module type printed and matched to the rule; AWQ-only has 0 clipped linears.
- Known-answer: the Qwen3.5-4B weights-only rerun must reproduce the direction of E-0086 (ours < awq-only); if not,
  the setup differs and the cell is UNRESOLVED.

## Cost
Dense models on engine93 (fp KV, batch-invariant, batched); hybrids on the E-0086 runner (KV / state BF16). The 8
first items per cell are timed; n is cut (same for all arms of a model) if the projection exceeds 20 GPU-h.
