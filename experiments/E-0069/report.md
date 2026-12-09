status: done

# Report E-0069: feasibility check for C-0154 (is there a post-release tail, and does it travel through historical KV?)

Qwen3.5-2B (/SSD/huggingface), BF16 W / KV, FP32 recurrent states. 64 development documents: 32 PG-19 + 32 FreeLaw
from pile-val. 4096-token FP prefill, then 2048 teacher-forced decode steps. In the perturbed streams the GDN state of
the named layer(s) is stored at 4/6-bit RTN after every decode step < T_r = 1024 (E-0064 grid, groups of 128). The
state is then **released**: restored to the FP state before step 1024.
Run: E-0069-full (GPU 3, pid 302370, rc 0, 641 s). Code hash `79c2955820d8143a05f8e8fa48248148b59b0f09c4701afb2d808f0ee35a1c85`
(run69.py unchanged since launch hash 7af844bf…). Verdict file: verdict.json. score.py reports
`verdict: none, problems: ["no predictions block"]`, lock_ok true. The prereg has no win / kill rows by design.

## Decision conditions (prereg "Decision after it")
**(a) Post-release excess at >= 20 half-lives has lower 95% bound > 0: NOT EVALUABLE as registered.**
- 20 layer-0 half-lives do not fit in the 1024 post-release steps for any reading of "half-life":
  - Gate-only, per head: median 463 tokens, slowest 5.1e6 tokens. 20 x median = 9261 steps.
  - Effective (gate plus delta-rule erasure, an addition, see Deviations): median 132, slowest 1076. 20 x 132 = 2645 steps.
- Latest measurable windows (l0q4 arm), excess NLL in nats:
  - [256, 1024) after release: **+0.0236** (SE 0.0029, lo95 +0.0179). pg19 +0.0262, freelaw +0.0209; 5/64 docs < 0.
  - [768, 1024) after release (5.8–7.7 effective median half-lives): **+0.0153** (SE 0.0037, lo95 +0.0081).
    pg19 +0.0214, freelaw +0.0091; 13/64 docs < 0.
  - In effective-median units: [1h, 2h) +0.0464 (lo95 +0.0354); [5h, 10h) +0.0151 (lo95 +0.0096).
- So a tail exists out to ~7.7 effective layer-0 half-lives. Beyond that it is unmeasured.
- Layer 0's own state is restored at release, so the error that persists sits in downstream GDN states and KV rows.
  Downstream effective half-lives are longer: layers 5, 12, 18, 20 have medians 404–802, and their propagated error
  norm at +1024 steps is 18–29% of its start. Most layers have heads that never halve within 2048 steps (censored).
  A "≥20 half-lives" clock on downstream heads is not affordable at all.
- Smallest change that makes (a) testable: define the half-life as the **effective layer-0 median (132 tokens)**,
  and decode >= 40 x 132 ≈ 5.3K steps after release so that the [20h, 40h) window fits.

**(b) KV-swap and reciprocal fractions resolvable to ±0.15 at an affordable n: HOLDS in [256, 1024), weaker in the last 256 steps; the ≥20 half-life window is not evaluable.**
Paired bootstrap, n = 64:

| window | removed by KV swap | carried by reciprocal | removed − carried | n for ±0.15 (rem / car) | n for ±0.12 |
|---|---|---|---|---|---|
| [256,1024) all | 0.664 [0.572, 0.756] | 0.555 [0.451, 0.642] | +0.110 [+0.048, +0.198] | 24 / 27 | 38 / 41 |
| [256,1024) pg19 | 0.622 [0.553, 0.692] | 0.533 [0.458, 0.601] | +0.089 [+0.043, +0.141] | 7 / 8 | 11 / 12 |
| [256,1024) freelaw | 0.717 [0.511, 0.925] | 0.581 [0.334, 0.754] | +0.136 [+0.013, +0.376] | 61 / 63 | 95 / 98 |
| [768,1024) all | 0.673 [0.535, 0.923] | 0.438 [−0.003, 0.594] | +0.235 [+0.064, +0.857] | 108 / 254 | 168 / 396 |
| [5h,10h) eff-median, all | 0.649 [0.529, 0.829] | 0.447 [0.226, 0.573] | +0.202 [+0.071, +0.543] | 65 / 86 | 101 / 134 |
| [0,16) all | 0.300 [0.216, 0.399] | 0.168 [0.083, 0.264] | +0.132 [+0.048, +0.229] | 24 / 24 | 38 / 37 |
| [64,256) all | 0.625 [0.469, 1.148] | 0.482 [0.398, 0.595] | +0.143 [+0.011, +0.621] | 329 / 28 | 513 / 43 |

- removed − carried > 0 in every window: the two swaps do not add up to one.
- FreeLaw makes the intervals wide; the tail is smaller there, so the denominators are near zero.
- n needed grows quickly as the window moves later and the tail shrinks: ~250–400 documents for [768,1024).
  At ≥20 effective half-lives the tail would be smaller still.

**(c) Full test fits ≤ 64 GPU-h: HOLDS for the smallest-change design; at the cap for a slowest-head clock.**
- Measured cost (RTX PRO 6000, batch 32): 0.727 GPU-ms per document per decode step.
  - 1.49 s per document per 2048-step perturbed stream; 1.74 s for FP with the trackers.
  - 0.74 s per 1024-step splice; prefill 0.11 s.
  - This whole check: 641 s = 0.18 GPU-h. Peak memory 26 GB.
- Projection A (effective-median clock): 1024 + 5.3K decode steps.
  - Streams: FP, 3 perturbed arms, KV swap + reciprocal for each perturbed arm.
  - That is ≈ 57K document-steps per document ≈ 42 s per document.
  - n = 512 → **5.9 GPU-h**. A W3 arm (AWQ/GPTQ fake-quant BF16 weights, same per-step cost) doubles the streams →
    **≈ 12 GPU-h**, plus one W3 calibration of the 2B model (not measured; assumed < 1 GPU-h).
- Projection B (slowest effective layer-0 head, 1076 tokens): ~44K decode steps, ~7x A → ≈ 41 GPU-h without W.
  Attention cost grows with the 48K context (factor not measured), so B is near or over the 64 GPU-h cap with a W arm.

## Item 1: the signal per arm (excess NLL vs FP, nats; mean (SE); argmax-flip rate vs FP)
| arm | pre-release [0,1024) | last 256 before release | post [0,16) | [16,64) | [64,256) | [256,1024) | [768,1024) |
|---|---|---|---|---|---|---|---|
| l0q4 | +0.784 (0.034), flip 0.37 | +0.851 (0.051) | +0.340 (0.043) | +0.158 (0.018) | +0.051 (0.012) | +0.0236 (0.0029), flip 0.072 | +0.0153 (0.0037) |
| l12q4 (layers 1+2 together) | +0.0229 (0.0054) | +0.0321 (0.0054) | +0.0181 (0.0092) | +0.0048 (0.0047) | −0.0023 (0.0040) | +0.0009 (0.0013) | −0.0003 (0.0025) |
| l20q4 (late control) | +0.0030 (0.0004) | +0.0044 (0.0009) | +0.0013 (0.0010) | +0.0002 (0.0005) | +0.0002 (0.0003) | +0.0000 (0.0001) | +0.0001 (0.0002) |
| l0q6 (6-bit, no EF) | +0.0121 (0.0013) | +0.0124 (0.0022) | +0.0039 (0.0077) | +0.0049 (0.0022) | −0.0033 (0.0056) | +0.0015 (0.0009) | +0.0019 (0.0007) |
| kvswap (from l0q4) | – | – | +0.238 (0.039) | +0.092 (0.012) | +0.019 (0.011) | +0.0079 (0.0014) | +0.0050 (0.0020) |
| recip (into FP) | – | – | +0.057 (0.017) | +0.045 (0.008) | +0.025 (0.006) | +0.0131 (0.0022) | +0.0067 (0.0032) |

- **Blow-up check, 6-bit without error feedback:** none.
  - l0q6 pre-release excess is flat: +0.0121 over the whole window vs +0.0124 in the last 256 steps.
  - l0q4 grows a little (0.784 → 0.851) and is very damaging: 37% argmax flips before release.
- **l12q4 and l20q4 leave no tail:** [256,1024) lo95 is −0.0016 and −0.0002; about 20–27 of 64 docs are below 0.
  - Per source, l12q4 [256,1024) is pg19 +0.0028 (SE 0.0009) and freelaw −0.0011 (SE 0.0024).
- **Half-lives:** full per-layer table in results/summary.md.
  - Layer 0, gate-only, per head: 0.3, 3703, 700, 0.2, 4.1, 1607, 2951, 198, 5.1e6, 202, 510, 0.3, 691, 0.7, 7742, 417.
  - Layer 0, effective, per head: 1, 885, 258, 1, 4, 400, 553, 91, 1076, 67, 223, 1, 144, 1, 1070, 121.
- The per-step curve is in results/curve.csv.

## Breakdown and outputs
- score.py per-level table: none. There are no prediction rows. per_unit.jsonl carries `by: {source}` on every line,
  and every table above is also given per source in results/summary.md.
- Failure types over 64 docs (counts of tokens / argmax flips):

  | stream | tokens with excess > 1 nat | tokens with excess < −1 nat | argmax flips |
  |---|---|---|---|
  | l0q4, pre-release | 19 236 | – | 24 363 (228 echo the input token) |
  | l0q4, post-release | 1 118 | 449 | 5 657 |
  | kvswap, post | 405 | 192 | 3 849 |
  | recip, post | 516 | 232 | 3 963 |
  | l0q6, post | 38 | 48 | 1 783 |
  | l12q4, post | 60 | 77 | 2 604 |
  | l20q4, post | 0 | 0 | 578 |

  - Damage is spread across many tokens with mild lifts; "echo" (repeating the input token) is rare.
- Examples (worst post-release token in the doc with the largest / smallest tail, [256, end)):
  - l0q4, largest tail: freelaw-48, tail +0.068.
    - Context …"Hepatitis B without the possibility of exemption, the" → target " exception".
    - NLL FP 0.885 vs 7.203; margin FP 0.88 vs 1.00; argmax FP " exception" vs l0q4 " School".
  - l0q4, smallest tail: freelaw-2156, tail −0.052. "…“actively resisting arrest by" → " physically".
    - NLL 6.53 vs 10.06; both argmax " flight".
  - kvswap, largest tail: pg19-60946, +0.028. "…then kept by\nColonel Jacob" → " Arnold".
    - NLL 6.84 vs 8.01; margins 6.38 vs 6.19; both argmax " Ford".
  - kvswap, smallest tail: freelaw-1353, −0.035. "…Before the Court of Appeals," → " Jeff".
    - NLL 3.68 vs 5.82; argmax " the" vs " we".
  - recip, largest tail: freelaw-686, +0.068. "…Exemption 4 and issue 1B discussed above," → " summary".
    - NLL 2.42 vs 12.40; both argmax " the".
  - recip, smallest tail: freelaw-2156, −0.058. "…Page " → "1".
    - NLL 5.81 vs 14.44; both argmax " the".
- Per doc and stream (NLL pre/post, margins, flips, worst step): results/outputs.jsonl.
  Per-step arrays: results/raw/batch{0,1}.npz.

## Checks
- The no-op splices are bit-identical over the 32 docs of batch 0 (max abs diff 0.0):
  - FP snapshot plus its own KV rows;
  - released l0q4 snapshot plus its own rows.
- l0q4 excess at decode step 0 (which reads the FP prefill state) is exactly 0.
- Prefill KV rows were checked equal before every splice.
- Known-answer contrast passes (removed 0.700, carried 0.700, expected 0.70 / 0.70).
- Sanity checks and known-answer details: results/smoke/smoke.md.

## Deviations from the prereg
1. **Documents.** pile-val "Gutenberg (PG-19)" + "FreeLaw", the first 32 per source with ≥ 6145 tokens.
   gov_report itself is the J corpus, and FreeLaw is the closest local report-style source.
   AWQ calibration skips pile-val samples over 512 tokens, so none of these was ever a calibration sample.
   Does not change a decision row.
2. **"Layers {1, 2}"** ran as one arm perturbing both layers together. **Late layer** = 20 (the last GDN block
   before attention layer 23). Splices ran for l0q4 only.
3. **Lockstep streams** were run as sequential streams of one batch with deep-copied snapshots at T_r.
   The inputs are identical, and the no-op splice reproduces the streams bit for bit.
4. **Release:** the state read by step T_r is the FP state; stores at steps < T_r are quantized.
5. **Windows** "at k half-lives" = post-release steps [k·h, 2k·h), with a 16-step minimum width.
   Reported for the gate-only slowest / median layer-0 head (registered), plus fixed windows.
6. **Addition (not registered): effective half-lives.** The real 4-bit error of the step-0 state is pushed through
   the linear part of the gated delta rule, E ← aE − b k(kᵀaE), during the FP stream. It is used only as an extra
   reference clock.
7. Paired SE plus a paired bootstrap (10 000 resamples) for every interval.

## Problems / what a fix round needs
- Condition (a) cannot be evaluated as written. Fix: the smallest change under (a), an effective-median clock and
  ≥ 5.3K post-release steps.
- The zombie wrapper processes listed under Cleanup could not be reaped.

## Calls
- 2026-12-09 · exec_1:
  - Selected documents; wrote the runner, analysis, sanity, known-answer and summary code.
  - Ran three smokes: E-0069-smoke rc 1 (grad tensor at save), smoke2 and smoke3 rc 0.
  - Ran the full run E-0069-full (rc 0, 0.18 GPU-h on GPU 3) and finalized. status: done.
  - Files: experiments/E-0069/{code/*, results/*, jobs.jsonl, report.md, verdict.json}.
  - No file outside experiments/E-0069 was changed.

## Cleanup
- **Deleted:**
  - results/smoke/ka_raw (2.8 MB) and ka_out (1.1 MB): synthetic known-answer data; the result stays in known_answer.json.
  - results/summary.err (empty).
- **Kept on purpose** (the audit and report use them):
  - results/raw (96 MB): per-step arrays of the full run.
  - results/smoke/raw (6.9 MB total smoke dir): no-op evidence for the smoke.
  - results/docs.pt (3.2 MB): the exact token ids.
  - logs, jobs.jsonl.
- **Processes:** none running. GPU 3 is back at 0 MiB.
  - The four nohup wrapper shells (pids 297681, 299640, 301361, 302370) are zombies reparented to the container's
    PID 1. They hold no resources and cannot be reaped from here.
