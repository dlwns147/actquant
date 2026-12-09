status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0065 — feasibility check for C-0152 (KV2 Jensen softmax bias vs accumulated error), Qwen3.5-2B, GSM8K TRAIN dev

## Milestones
- [x] code written: code/kv65.py (KV session: E-0061 KIVI imported unchanged + Δ tracking, bias correction /
      injection attention hook, rotation-INT2), run65.py (E-0064 scorer + sampler imported unchanged), make_ids.py,
      known_answer.py, smoke.sh, finalize.py, finalize.sh, launch.sh, bias_struct.py, examples.py, failtypes.py, env.sh
- [x] sanity / known-answer tests: all pass (results/smoke/known_answer.json, results/smoke/smoke.md)
- [x] smoke through the production runner: 2 items x 256 tokens, 7 arms greedy + kv16 / kv2 sampled, rc 0;
      per_unit.jsonl + metrics.json written; score.py: verdict "none", problem "no ```predictions block" (expected:
      feasibility, no win / kill rows), lock_ok true. Smoke code hash df6f506069b79fb6…67567dc
- [x] dev runs (10 jobs, run ids E-0065-dev-<arm>-<decoder>, all rc 0) + bias-structure job E-0065-biasstruct (rc 0)
- [x] done: finalize.sh -> results/per_unit.jsonl, finalize.done (10 run ids); verdict.json (score.py: "none", same
      expected problem). Final code hash c226384e7069b2d84d921ea7147f60850873e0eaa05cf3e05f7f75870fc28016
      (run65.py / kv65.py unchanged since the smoke; files added after it: launch.sh, finalize.sh, bias_struct.py
      [smoke-tested on 2 items, results/smoke/bias_struct.*], examples.py, failtypes.py)
- GPU use: 1.07 job-hours (12 jobs; the 10 dev jobs ran two per GPU on 0, 1, 3, 4, 6) ≈ 0.6 GPU-h. Cap 8.

Protocol run: Qwen3.5-2B (/SSD/huggingface), weights BF16, GDN recurrent / conv state native (no state quantization),
sdpa. KV per E-0061 (KIVI: K per channel in 32-token groups, V per token in 32-channel groups, last 32 tokens BF16,
quantize-after-every-forward; K = V bits). 100 GSM8K TRAIN items (random.Random(6500).sample(range(7473),100);
results/dev_ids.json; no test item run). E-0064 protocol: thinking mode, 4,096 cap, EOS-only stop, token-level
completion scorer (scorer.score_ids), sampler = E-0064 SeededSampler (per-item seeds 64000+idx; paired draws across
arms); greedy = argmax with the same signal recording. bs 100 (one batch).

## The three decision conditions
**(a) FP − KV2 dev gap ≥ 0.10: met on the point estimate, both decoders.** Greedy 0.19 − 0.07 = **+0.12** (paired
bootstrap 95% [+0.04, +0.21]; discordant 16 FP✓/KV2✗ vs 4 FP✗/KV2✓). Sampled 0.18 − 0.06 = **+0.12** [+0.04, +0.20]
(15 / 3). The lower bounds are below 0.10. KV3: greedy +0.06 [−0.02, +0.14], sampled −0.02 [−0.11, +0.07].
Absolute accuracies are low because the 4,096 cap dominates: FP caps 79% (greedy) / 82% (sampled), KV2 92% / 94%
(E-0064's 2B FP on its test draw: 0.15 acc, 85% caps on 160 items so far — same regime).

**(b) Bias structure: not "inert by construction"; it acts almost only as a quantized-vs-window offset.** Per layer
(16 dev items, FP greedy outputs teacher-forced to ≤ 2,048 tokens, every 32nd decode position, 8 heads, 7,416
(position, head) rows per layer; medians):

| layer | sd logit s | b: within-group sd | b: between-group sd | b: mean over quantized (= gap to window, b_win = 0) | between sd / sd s | window mass FP → +b (inject) / KV2 / KV2−b | TV(p, p+b) | TV(p, KV2) | TV(p, KV2−b) Taylor / exact | TV(p, rot2) | p-weighted realized shift ŝ−s vs predicted b (corr) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 2.23 | 0 | 0.0147 | 0.117 | 0.67% | 0.259 → 0.237 / 0.232 / 0.253 | 0.0185 | 0.140 | 0.132 / 0.132 | 0.226 | +0.039 vs +0.120 (+0.06) |
| 7 | 2.63 | 0 | 0.0226 | 0.146 | 0.85% | 0.192 → 0.170 / 0.166 / 0.187 | 0.0201 | 0.157 | 0.149 / 0.149 | 0.251 | +0.058 vs +0.151 (+0.05) |
| 11 | 2.70 | 0 | 0.0192 | 0.144 | 0.71% | 0.116 → 0.101 / 0.096 / 0.110 | 0.0153 | 0.176 | 0.169 / 0.169 | 0.248 | +0.055 vs +0.144 (+0.18) |
| 15 | 2.54 | 0 | 0.0144 | 0.120 | 0.56% | 0.122 → 0.110 / 0.106 / 0.119 | 0.0127 | 0.154 | 0.149 / 0.149 | 0.249 | +0.055 vs +0.123 (+0.12) |
| 19 | 2.33 | 0 | 0.0096 | 0.106 | 0.41% | 0.124 → 0.114 / 0.107 / 0.119 | 0.0110 | 0.152 | 0.146 / 0.146 | 0.245 | +0.064 vs +0.107 (+0.15) |
| 23 | 2.17 | 0 | 0.0111 | 0.103 | 0.50% | 0.218 → 0.201 / 0.195 / 0.211 | 0.0132 | 0.130 | 0.124 / 0.124 | 0.206 | +0.053 vs +0.106 (+0.08) |

Facts: within a KIVI K group Δ is shared, so b is exactly constant inside a group (measured 0). Between-group
variation is 0.4–0.9% of the logit spread. The quantized-vs-window offset (0.10–0.15 nats; max b over all rows 0.30–0.69)
moves 1.0–1.8 points of attention mass off the BF16 window (median of per-position differences), about the same
as KV2's realized window-mass shift (−1.0 to −1.9 points). But it is 7–15% of KV2's total attention perturbation (median TV(p,p+b)/TV(p,KV2)
0.07–0.15 per layer; per-head table in results/full/bias_struct.md, heads with window mass > 0.9 e.g. L23 h2 / h6
have TV ≤ 0.02 for every arm). The zero-byte correction lowers median TV to KV2 by 4–6% (0.130–0.176 →
0.124–0.169); Taylor and exact forms agree to 1e-4 (a is small on real keys). The realized p-weighted logit shift
ŝ−s (+0.04 to +0.06) is positive but ~40% of the predicted b, correlation across positions 0.05–0.18.
On the 2 smoke items the same picture held (results/smoke/bias_struct.md).

**(c) 300 test items × 7 arms ≤ 64 GPU-h: met.** Measured wall for 100 items in one batch of 100 (4,096 steps,
sharing the GPU with one other job): kv16 319–335 s, kv3 320–369, kv2 319–368, kv2_taylor 374, kv2_exact 406,
fp_inject 374, rot2 306 (gen tok/s per job 947–1,323; peak 10.8–13.9 GiB). Projection for 300 items = 3 batches:
≤ 3 × 406 s = 0.34 h per arm×decoder job. 7 arms × 2 decoders = 14 jobs → **≤ 4.7 GPU-h** counting each job as a full
GPU (≈ 2.4 GPU-h at two jobs per GPU as run); greedy-only 7 jobs ≤ 2.4 GPU-h. (GDN runs the PyTorch reference path,
no flash-linear-attention, as E-0064.)

## Item 3: the locked formulas (no α, no scale fitted; nothing tuned on dev)
- KV2 K step per (kv head, 32-token group g, channel c): Δ_gc = (max − min)/3 over the group's valid tokens (the stored
  KIVI scale). Residual-window tokens: Δ = 0.
- Taylor bias: b_i = Σ_c q_c² Δ_{g(i)c}² / (24 d), d = 256, q = post-RoPE query of the attention head (GQA: kv head
  h // 4). Exact: b_i = Σ_c log(sinh a_ic / a_ic), a_ic = |q_c| Δ_{g(i)c} / (2√d).
- Correction arms (kv2_taylor, kv2_exact): logits of KV2 attention − b (additive term in sdpa). Zero extra bytes (uses
  the stored K scales).
- Bias-only injection (fp_inject): FP K and V, logits + b_Taylor with Δ from the KV2 grouping of the FP keys.
- Known-answer tests (results/smoke/smoke.md): exact form vs Monte-Carlo E[exp(q·e/√d)] on a synthetic row with planted
  outlier channels: |z| ≤ 0.75 (Taylor overestimates there, 7.8 vs 5.9 at large a); exact correction recovers
  log E[exp(ŝ−b)] − s = 0 within MC error; attention hook vs float64 reference: mass error ≤ 0.002, planted bias
  (0.003, 0.017, 0.062, 0.132) recovered as log-mass-ratio shifts (−0.002, −0.013, −0.059, −0.129) for the correction
  and (+0.003, +0.015, +0.064, +0.133) for the injection; zero-bias hook == transformers sdpa exactly (diff 0).

## Item 4: rotation-INT2 comparator
rot2: K̂ = Q(K Hᵀ) H, H = orthonormal Walsh–Hadamard (256), Q = asym RTN 2-bit per token in groups of 32 rotated
channels; V = KIVI 2-bit as kv2; same schedule / 32-token window. Bytes per token per kv head for K: 64 B codes + 32 B
fp16 scale/zero = 96 B, identical to KIVI-2 (32 per-channel scale/zero pairs amortised over 32 tokens); H is
parameter-free (0 B). On synthetic outlier keys its K error is lower (rel. 0.33 vs 0.39), but on real keys its attention
TV to FP is higher than KV2's in every layer (0.21–0.25 vs 0.13–0.18) and its dev accuracy is the lowest (0.02 greedy).

## Breakdown and outputs (dev, n = 100 per arm; results/full/summary.md, failtypes.md, examples.md)
| arm_decoder | acc | gap vs kv16 [95% CI] | FP✓arm✗ / FP✗arm✓ | cap | loop (8-gram rep > 0.5) | mean tok | failure types |
|---|---|---|---|---|---|---|---|
| kv16_greedy | 0.19 | — | — | 0.79 | 0.32 | 3546 | cap_open_think 47, +loop 32, wrong_number 2 |
| kv3_greedy | 0.13 | +0.06 [−0.02, +0.14] | 12 / 6 | 0.86 | 0.31 | 3709 | cap_open_think 54, +loop 31, cap_after_think 1, wrong 1 |
| kv2_greedy | 0.07 | +0.12 [+0.04, +0.21] | 16 / 4 | 0.92 | 0.56 | 3877 | cap_open_think 36, +loop 56, wrong 1 |
| kv2_taylor_greedy | 0.06 | +0.13 [+0.04, +0.21] | 17 / 4 | 0.93 | 0.52 | 3889 | cap_open_think 41, +loop 52, wrong 1 |
| kv2_exact_greedy | 0.08 | +0.11 [+0.02, +0.20] | 16 / 5 | 0.91 | 0.51 | 3842 | cap_open_think 40, +loop 51, wrong 1 |
| fp_inject_greedy | 0.15 | +0.04 [−0.04, +0.12] | 11 / 7 | 0.83 | 0.30 | 3635 | cap_open_think 53, +loop 30, wrong 2 |
| rot2_greedy | 0.02 | +0.17 [+0.09, +0.25] | 19 / 2 | 0.98 | 0.67 | 4054 | cap_open_think 31, +loop 67 |
| kv16_sampled | 0.18 | — | — | 0.82 | 0.00 | 3678 | cap_open_think 81, cap_after_think 1 |
| kv3_sampled | 0.20 | −0.02 [−0.11, +0.07] | 10 / 12 | 0.80 | 0.00 | 3606 | cap_open_think 79, cap_after_think 1 |
| kv2_sampled | 0.06 | +0.12 [+0.04, +0.20] | 15 / 3 | 0.94 | 0.03 | 3967 | cap_open_think 91, +loop 3 |

On dev (descriptive, not a C-0152 test): the corrections recover −0.01 (Taylor) / +0.01 (exact) of the 0.12 greedy
gap; the injection reproduces 0.04 of it (33%, CI includes 0).

Failure types: almost every error is a cap hit with the thinking still open. Cap rows in which the gold already
appeared as the whole-text answer (reached inside the thinking, never closed): kv16 30/79 greedy, 21/82 sampled; kv2
31/92, 21/94; taylor 35/93; exact 30/91; inject 28/83; rot2 25/98. Greedy KV2 turns more caps into exact loops (56 vs
32); sampled runs almost never loop (0–3) but still cap (KV2 91 vs FP 81). Signals: greedy median raw top1−top2 margin
7.5–8.0 in every arm, low-margin (< 0.5) step fraction 0.071 FP vs 0.062 KV2 vs 0.055 rot2; entropy of the last 256
steps of cap rows 0.17 FP vs 0.13 KV2 / 0.11 corrections / 0.075 rot2 (looping = confident repetition). Correct rows
close </think> at median 1,057 tokens (FP greedy) vs 1,080 (KV2), 1,754 (rot2). Per-step margin / entropy traces:
results/full/raw/*.traces.npz.

Examples (quoted tails; more in results/full/examples.md):
- kv2_greedy loss, idx 677 (gold 400): FP correct in 929 tok, margin med 6.25: "…$$50 \text{ feet} \times \$8/\text{foot} = \$400$$ ⏎ Mr. Caiden is required to pay $400. ⏎ \boxed{400}<|im_end|>". KV2: cap, 4,096 tok, rep 0.20, margin med 3.50: "…Is it possible he needs 300, gets 250, so he pays for 50. ⏎ Is it possible he needs 300, gets 250, so he pays for 50. ⏎ Is it possible he".
- kv2_greedy win, idx 194 (gold 322): KV2 correct in 1,288 tok: "…$$\$334 - \$12 = \$322$$ … \boxed{322}<|im_end|>"; FP caps with the answer inside the thinking: "…Wait, I'll write \boxed{322} and mention it is dollars in the text. ⏎ Actually, looking at the user prompt, it's a math word problem. ⏎ I will write \".
- kv2_exact_greedy loss, idx 677: cap, rep 0.70, margin med 10.88, ent last256 0.001: "…Is it possible the 250 is a discount on the *price*? No, "for free" implies value. ⏎ Is it possible the 250 is a discount on the *price*? …".
- fp_inject_greedy win, idx 649 (gold 2): inject correct in 1,161 tok "…The students will spend altogether **$2.00**. ⏎ \boxed{2}"; FP loops at cap: "Maybe Tolu is a typo for "Tolu" (a name). ⏎ Maybe Tolu is a typo …". Loss idx 677: inject caps after writing "I will box \boxed{400}." inside the thinking.

Files: results/per_unit.jsonl (metrics correct / hit_cap / loop / n_tokens, by arm, decoder), results/metrics.json,
results/outputs.jsonl (every unit × arm: counts, ftype, signals, decoded tail, pointer to the raw row with full ids),
results/full/raw/*.jsonl|.info.json|.traces.npz, results/full/bias_struct.{json,md}, verdict.json.

## Deviations from the prereg
- Rotation comparator granularity: per-token groups of 32 rotated channels (QuaRot-style) rather than KIVI's
  per-channel token groups; bytes matched exactly (96 B / token / kv head for K). One variant only.
- The correction / injection / rot2 arms ran greedy only; both decoders were run for kv16 / kv3 / kv2 (item 1). Their
  dev accuracies are recorded (the prereg asked only to implement and validate them; nothing was fitted).
- fp_inject uses the Taylor b only (no exact-form injection arm).
- Bias structure (item 2) is measured on FP greedy trajectories of 16 items (≤ 2,048 tokens, every 32nd position), not
  on KV2 trajectories, and only for K (V quantization is outside the Jensen term).
- When a bias is active the hook calls sdpa with repeat_kv and a BF16 additive mask (b rounded to ~2⁻⁸ relative);
  with zero bias it equals transformers' sdpa exactly (test F). With no quantized group the stock path is used.
- Throughput measured two jobs per GPU while E-0064 used GPUs 2, 5, 7.
None of these changes what a win / kill row compares (the prereg has none).

## Problems / what a fix round needs
None blocking. Note for the C-0152 prereg: 79–94% of items hit the 4,096 cap with open thinking, so accuracy differences
are mostly cap / loop differences (KV2 converts caps into exact loops under greedy).

## Calls
- 2026-12-09 · exec_1: wrote code (kv65.py, run65.py, make_ids.py, known_answer.py, smoke.sh, finalize.py, finalize.sh,
  launch.sh, bias_struct.py, examples.py, failtypes.py, env.sh), known-answer tests, smoke, 10 dev runs + bias-structure
  job on GPUs 0, 1, 3, 4, 6, finalize, score.py → verdict.json, this report. Files changed: only inside
  experiments/E-0065/ (code/, results/, jobs.jsonl, report.md, verdict.json). No file outside it.

## Cleanup
- Deleted: nothing needed deleting — no caches, temp files, environments or __pycache__ were created
  (PYTHONDONTWRITEBYTECODE=1); no copies on other servers; all jobs ended (no background process left).
- Left on purpose: results/smoke/ (712 KB; smoke.md, known_answer.json, smoke raw rows and bias_struct cited by
  smoke.md), results/full/ (63 MB: raw rows 31 MB with full token ids + traces, bias_struct.json 32 MB per-position
  rows — the audit and a C-0152 prereg read them), results/logs/, jobs.jsonl. GPUs 0, 1, 3, 4, 6 are free.
