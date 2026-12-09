# E-0054 smoke

Host gs15 container 163f1ef530de, GPUs 3 (4B) / 4 (2B), RTX PRO 6000 Blackwell, torch 2.11.0+cu128, transformers 5.26.0,
no flash-linear-attention / causal-conv1d (transformers' reference PyTorch GDN path; hub kernels off: HF offline,
USE_HUB_KERNELS=NO). Repos: hybridquant @5032cac, StateQuant @71d6db6, cloned to /SSD/actquant_rloop/E-0054/.

## Sanity test (prereg)
| check | expected | actual (2B) | actual (4B) | tolerance |
|---|---|---|---|---|
| hybridquant identity (16-bit KV and state, hooks installed) vs unpatched: max abs logit diff, prefill + 32 greedy decode steps | 0.0 | 0.0 (tokens equal) | 0.0 (tokens equal) | 0 |
| statequant Identity, Schedule(prefill=end, decode=1, buffer_bits=0) vs unpatched | 0.0 | 0.0 | 0.0 | 0 |
| statequant Identity, Schedule(prefill=256, decode=4, buffer_bits=0) (the repo's own identity test) | 0.0 | 0.0 | 0.0 | 0 |
| statequant Identity with the DEFAULT Schedule (int8 k/v decode buffer) | not an identity | 6.47 (tokens equal) | 28.56 (tokens differ) | - |
| hybridquant hook coverage at KV4/S8 (every attention and GDN layer fires) | PASS | PASS | PASS | - |
| BF16 GSM8K 4B within 0.05 of 0.600 | 0.600 +- 0.05 | - | full run only (smoke n=5: 0.80) | 0.05 |

The 32K prompt path: unpatched forward == statequant Identity in 256- and 4096-token pieces, bit for bit (NLL 2.442744 at
32K on 4B; 2.342739 on 2B; results/smoke/diag_ppl_ref.jsonl). So the chunked path is consistent.

## Production scorer on 5 units per arm (results/smoke/)
- GSM8K: hybridquant `scripts/run_gsm8k.py` unchanged, the published configs (thinking, T=1.0, top_p 0.95, top_k 20,
  max_new_tokens 4096, the repo's committed 200-problem subset file), `--n-problems 5 --batch-size 5`.
  4B: fp 0.80, kv4 0.60, s8 0.40, s8ef 0.20; 2B: fp 0.20, kv4 0.20, s8 0.00, s8ef 0.00 (n=5 each; cap hits 4/2/3/4 and
  4/5/5/5 of 5). 234 s (2B) / 434-446 s (4B) per batch of 5 with 4 cells sharing one GPU.
- NIAH 16K (`scripts/run_niah.py`, depths 0.1..0.9 x 1): 4B fp 5/5, kv2 5/5; 2B fp 5/5, kv2 3/5. Needle codes equal the
  published rows' codes for the same (depth, idx) on 4B (5/5).
- PACE 32K PPL (code/pace_ppl.py, 1 window): 4B none 11.505, pace48 10.433 (6.80 resident bits / state value);
  2B none 10.410, pace48 11.547 (6.93 b/v).
- Trace NLL (code/trace_nll.py, 2 E-0049 items, first 256 generated tokens): see the trace rerun section below.
- finalize.py -> per_unit.jsonl (104 rows before the trace rerun), outputs.jsonl, metrics.json, acceptance.md.
- `python scripts/score.py experiments/E-0054 --results results/smoke`: rc 0, verdict "none", problems: ["no
  ```predictions block with rows in prereg.md"] (engineering prereg, no win/kill rows by design), lock_ok true,
  prereg sha256 7d31922ca85df694a796239eb96b6f19b6f3128e81252abeec55f0dec4ff3b25. Full output: score_smoke.txt.

## Known-answer contrast (code/known_answer.py -> known_answer.json)
The registered estimand is ours - published. Feeding the repo's published per-problem rows (4B, seed 0, S8 cell,
accuracy 0.345 on 200) through finalize.py --require-full:
- as the s8 arm: expected ours 0.345, ours - published = 0.000, reproduced True -> got 0.345, 0.000, True.
- as the fp arm: expected ours 0.345, ours - published(0.600) = -0.255, outside [0.532, 0.668] -> reproduced False
  -> got 0.345, -0.255, False. PASS (sign and size as the formula predicts).

## Trace smoke (first attempt killed, rerun)
The first 4B smoke (E-0054-smoke-4b) ended rc 14: STEPQuant's calibration ran its `finalize` fit on CPU (statequant's
`calibrate` calls `finalize()` with the default device='cpu'); after 20+ min at 3300 % CPU and 0 % GPU it was killed
(pid 42519). Fix in code/trace_nll.py only: `q.finalize = partial(q.finalize, device="cuda")` (the repo's fused fit on
CUDA). Partial rows of the killed attempt: trace_killed_4b.jsonl.txt / .log (fp and gga4 on 2 items, not used).

Rerun E-0054-smoke-trace-4b (rc 0): 2 items x first 256 generated tokens, mean NLL per item
| arm | idx 0 | idx 1 | resident bits / state value | calibration |
|---|---|---|---|---|
| fp (unpatched, cached decode) | 0.12656 | 0.08896 | - | - |
| gga4 (statequant `sq.gga(4)`) | 0.15802 | 0.09564 | 4.747 | 279 s (32 x 2048 WikiText-2 train, fwd + bwd) |
| stepquant4 (statequant preset `stepquant4`) | 0.17301 | 0.11083 | 4.542 | 452 s (same 32 x 2048 tokens, fit on CUDA) |
Parity with E-0049's fp arm on the same item: E-0049 idx 0 nll over tokens 0-255 = 0.12565 vs ours 0.12656.

## Code hash
`find code -type f | sort | xargs sha256sum | sha256sum` (inside experiments/E-0054):
- at the passing smoke (all scorers final): 327d435de98c9e44c36cd31aa73282b6848091f740d5ea4dc997c4380e274035
- at launch: 44d8077793e48a898c8f793281cad59f5017b3d99326a05906d17a3a28d91e9f (differs only in code/launch.sh: split
  into gpu3 / gpu4 parts and an `if` for the trace line; no scorer file changed after the smoke)
