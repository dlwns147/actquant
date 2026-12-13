# E-0118 — does the KV-vs-state trade-off reverse across memory caps? (PK vs state-compressed PK at b_eq 1.0 and 3.5)

- Id: E-0118
- Revision: 2 (review 1: Codex, ok_to_lock false; one paired decision replaces the 5-arm x 4-cap curve)
- Gap: D-094 asks for KV and state re-optimized online as output grows under a FAMILY of per-sequence caps. No run has measured on one item set whether the best KV x state split changes with the cap; E-0108 static cells suggest it (state compression best at low caps, fp32 state above ~150-200 MB) but those cells stop at L(M) and were measured on another cohort. If the split does not reverse, a cap-dependent online policy has no target and D1 must raise per-byte representation quality instead.
- Parent: E-0108 (static grid, crossover by cap); E-0111 (one cap; verdict unreviewed, Q-048 — its rows are NOT used here); E-0117 (joint online score retired, Q-049).
- Premises: KV bytes per token 2,048 b + 512 B (E-0116 bytes116 ledger formula, reproduces 2 / 3 / 4 b exactly; audited in E-0116 review 1); fp32 GDN state 50,331,648 B, conv 1,179,648 B, GGA+PW state 9.09 MB (E-0109 / E-0111 mem111); E-0115 paired SE (3-seed mean, n = 1086) 0.59-0.77 pt, worst 1.01-1.17 (done).
- Author: claude (kit e9e57d9; reviewer codex)
- Gate objections: none (non-gated baseline run)
- Cap definition (new, PI 12-14): M(b_eq) = fp32 state + conv + (2,048 b_eq + 512) x (P + 16,384), the memory at which fp32 state leaves b_eq KV bits per token for the whole 16K output. P = each item's own prompt length (per-item cap). b_eq = 1.0 (~95 MB at P = 512: KV2 + fp32 does not fit; state compression or eviction is forced) and b_eq = 3.5 (~181 MB: KV3 + fp32 fits with headroom). The fit points of static cells (129 / 164 / 199 MB) are avoided on purpose. Each cap is also reported as fp16-token equivalents (BreadthKV unit) and mean KV bits (PM-KVQ unit).
- Accounting: peak over the generation of prompt KV + generated KV + bf16 residual window (128 tokens) + state + conv + PW queue + codec staging / conversion workspace + reserved unused capacity; weights and activations excluded (identical across arms). bytes116.Ledger computes it per item; any arm whose ledger peak exceeds M is shrunk (retained-token count) until it passes, recorded.
- Cap-hit rule (review 1, K3S5 stopping): no arm stops early. When an arm's schedule has reached its lowest KV width and the ledger would exceed M, it evicts generated KV blocks by SnapKV-D score (E-0113 vllm113 machinery; prompt and the 128-token window protected). The rule is identical for both arms, so the contrast is the KV-vs-state split, not who stops first.
- Strongest comparator: PM-KVQ-style progressive KV with fp32 state (PK, E-0111 implementation: per-layer thresholds by reservation, 16->8->4->2). Not the published PM-KVQ (integer-programmed block widths + positional-interpolation reparameterization): superiority over PM-KVQ as published stays unresolved, recorded.
- Published reference numbers: none reproduced (PM-KVQ Table 2 is DeepSeek-R1-Distill-Qwen-7B AIME at 32K; GGA+PW Table 7 is a different task mix at 5.784 b); no reproduction tolerance claimed.
- Gate lines: none
- Suite: v1 long-output MATH, output cap 16,384, scorer finalize87 (boxed answer, capped = 0). Deviation: cohort = E-0111 'pm' 1,086 MATH items instead of short200 + e90 + new200, because its paired noise is measured (E-0115 / E-0116) and the precision target below needs > 1,000 items; long input not run (E-0108: insensitive across these cells).
- Estimand (one decision): interaction I = [acc(SPK) - acc(PK)] at b_eq 1.0 minus [acc(SPK) - acc(PK)] at b_eq 3.5, paired per item, 3-seed mean per item.
- Hypothesis: at b_eq 1.0 compressing the state buys KV bits / retention (SPK > PK); at b_eq 3.5 fp32 state wins (PK >= SPK, E-0100 state damage) -> I >= +3 pt.
- Rival mechanism: state compression never pays per byte at any cap (E-0100: compressed running state -24 to -43 pt at 32K), so SPK - PK <= 0 at both caps and I ~ 0; or the cap-hit eviction dominates both arms equally at b_eq 1.0 and I ~ 0.
- Code change: small (cap per item from the formula into run111b reservation; PK + SnapKV-D fallback = vllm111 PK path + vllm113 eviction hook, copied)
- Inputs: experiments/E-0111/code/{run111b.py, vllm111.py, pm111.py, score111b.py, select111.py}; experiments/E-0113/code/vllm113.py; experiments/E-0116/code/bytes116.py; E-0111 pm item list (pool111_math, eligible ids).
- Units: item (MATH pm problem); 3 seeds per item (64000 + idx + k, k = 0, 1, 2) averaged within item; item is the independent unit.
- Units per arm: 1,086 items x 3 seeds per cap
- Pairing: paired (same items, seeds, sampler across both arms and both caps)
- Arms (each at both caps):
  1. PK: fp32 state, progressive KV 16->8->4->2 sized to M, SnapKV-D fallback at the cap
  2. SPK: GGA+PW state from the first token (E-0111 LSP with switch length 0), the same progressive KV sized to M - state savings, same fallback
- Runs on: gs15 RTX PRO 6000 (vLLM 0.35 fake quant); all arms on one GPU type; per_unit rows carry ran_on from torch.cuda.get_device_name.
- Scorer: E-0111 score111b.py (finalize87); per_unit rows via scripts/score.py.
- Breakdown: cap, arm, A0 output-length bin (<8K, 8-12K, 12-16K), cap-hit / eviction flag.
- Recorded: per unit output tokens, step of first eviction, evicted count, final KV widths, ledger peak, correctness, generated text.
- Sanity test: (a) evict-nothing PK at a cap that never binds reproduces E-0113's bit-exact KV3 check on 50 items; (b) ledger peak <= M on every unit (hard check, the run refuses to score otherwise); (c) SPK at switch length 0 matches LSP code path on a 20-item smoke.
- Sample size: within-cap contrast SE at 3-seed means, n = 1,086: 0.6-0.8 pt (E-0115 / E-0116 measured, worst 1.17); the interaction of two independent-cap contrasts on the same items has SE <= sqrt(2) x 0.8 = 1.13 pt (worst 1.65). Two-sided 95% half-width 2.2 pt (worst 3.2) < the 3.0 pt decision gap at the measured SE; a single test, no multiplicity.
- Test: paired bootstrap over items (10k resamples) of I; one test.
- Threshold basis: 3.0 pt = the smallest reversal worth a cap-dependent policy (below it a single schedule loses < 1.5 pt at either cap); also exceeds the 2.2 pt half-width.
- Decision (the executable rule = the prediction rows): WIN if I >= +3.0 and the 95% lower bound > 0; KILL if the 95% upper bound of I < +3.0; otherwise precision-limited (reported, no action). Realized SE is reported; if it exceeds 1.53 pt (KILL unreachable at I = 0) the run is labelled precision-limited before reading I.
- Budget: <= 24 GPU-h (12 arm x cap x seed jobs; endpoint smoke timing first on 50 items; if the smoke projects > 4 h wall clock on 6 gs15 GPUs, seeds 1-2 go to the Slurm RTXPro6000 pool — same GPU type); wall clock ~4 h.
- Where: gs15 GPUs free at launch (not 3, 6); Slurm RTXPro6000 pool (aqrl_E0118_*).
- Actions: WIN -> the D-094 method target is cap-dependent: a gated batch on an online policy that trades state precision for KV bits by remaining budget (scored with a horizon that sees state accumulation, Q-049 caveat), with caps b_eq {0.5, 1.0, 1.5, 2.5, 3.5}; KILL -> one KV x state split serves every cap: the next batch targets per-byte KV representation under PK's schedule (O-new-3 gap A0 .963 vs PK .736).
- Review 1 issue 1: accepted — one paired decision (interaction I, one test, no Holm) replaces the 4-arm x 4-cap Holm family; SE from measured E-0115 / E-0116 noise (<= 1.13 pt) gives half-width 2.2 < gap 3.0; the prediction rows and the decision rule are the same rule. Prose points also answered: per-item cap from a formula (no reuse of unreviewed E-0111 rows), no early stop (common eviction fallback), EV3 proxy dropped, Suite cohort deviation stated, PM-KVQ as published stays unresolved, timing smoke before launch.

```predictions
- {role: win, metric: accuracy_interaction, group: "SPK-PK@b1.0 minus SPK-PK@b3.5", vs: zero, direction: above, threshold: 0.03}
- {role: kill, metric: accuracy_interaction_upper95, group: "SPK-PK@b1.0 minus SPK-PK@b3.5", vs: zero, direction: below, threshold: 0.03}
```
- Review 2 issue 1: accepted — probe p1 measures the endpoint precision for the registered recipes (discordance both directions per cap, 3-seed per-item contrast, cross-cap covariance, projected SE at the locked n) before resubmission. The design is also widened (PI 12-14, user: not only 16K output, not only 5.8-b state) in revision 3: caps M in {64, 80, 96, 128, 160} MB applied to length-stratified items (A0 natural length 2-4K / 4-8K / 8-12K / 12-16K), state levels S-9 (GGA@4+PW), S-12 (GGA@6+PW), S-20 / S-30 (GGA with an fp32 head option at 20 / 30 MB), S-50 (fp32); p1 also builds the item strata and the S-20 / S-30 plans.
