## K1: does W4 change which blocks' KV precision matters on long reasoning?

**Nearest published work**
- **PM-KVQ (arXiv:2505.18610).** It allocates KV bits per block with a first-order Taylor sensitivity: "a first-order Taylor approximation to estimate the sensitivity of the model output", summing the gradient-weighted K and V quantization error per block (Eq. 5). It quantizes only the KV cache, with no weight-quantization experiments. It also does not say whether the gradients are taken on BF16 or quantized weights. The method itself works on whatever model is loaded.
- **KV Pareto (arXiv:2512.01953).** It studies joint KV × weight-quantization interactions at the systems level. I could not read its body to confirm whether it allocates KV bits per layer.
- **Liu et al. (arXiv:2504.04823)** and **arXiv:2510.10964.** Both benchmark W, KV and W+KV on reasoning models. Neither tests whether the per-block KV ranking changes under W quantization.
- So the exact question is open in print. It is open mostly because the default practice answers it implicitly: you calibrate the KV sensitivity on the model you deploy.

**Nearest internal record**
- T-3 rival (a): the analysis/v5 Sobol first-order is about 0.99.
- E-0037 (kill, transfer ratio 0.998) and G-0158, whose `revive_if` asks for long-decode-horizon measurements.
- E-0036 (hold).
- The parent is PI-6: dense joint W + progressive-KV allocation versus the knapsack and PM-KVQ at equal peak memory on long-CoT. K1 is the gate's revision path for PI-6.
- Every internal reading predicts the rival. That fits the physics: AWQ g128 W4 moves K/Q outputs by a few percent, while KIVI-2 error is several times larger. Which blocks are KV-fragile comes mostly from layer role and key-outlier structure, and W4 with AWQ salient-channel protection keeps both.

**Strongest case against**
1. **The win branch is a pipeline-order knob.** If the ranking reorders, the action is "compute the PM-KVQ / KVTuner sensitivity on the W4 model instead of BF16." Any practitioner already does that by default, and PM-KVQ's gradient score does it automatically. That is not a joint allocator: it only conditions in one direction (KV on a fixed uniform W4) and says nothing about whether the W allocation should depend on the KV allocation. A reviewer would call "recalibrate on the deployed model" incremental.
2. **The loss branch is a re-measurement of a prior the project already holds** (Sobol 0.99, transfer 0.998), extended to a new generation length. It changes nothing a weight allocator does. That makes this close to `measurement-only`: neither outcome yields a method or metric. Win gives a calibration-order rule; loss gives "compose as before."
3. **The test cannot decide on its registered units.**
   - The Spearman ρ is taken over 9 blocks. If the confidence interval is over blocks, "upper 95% < 0.7" needs an observed ρ near 0, and "lower 95% > 0.85" needs about 0.98, so almost every outcome falls between win and kill. If the interval is a bootstrap over rollouts, the test needs a BF16-vs-BF16 split-half ρ as the noise ceiling, and none is registered.
   - There is also a confound. The sensitivities come from self-generated traces under each weight setting, so the BF16 and W4 sets are scored on different traces. A low ρ could then reflect trace content, not W-conditioning. A valid test teacher-forces the same traces under both weight settings.
   - The pick gain is a binary KV2/KV4 choice per block at one budget. Two picks whose top quartiles differ by at least 3 blocks differ in about 2–3 block assignments. On 300 items the paired SE is about 1.5–2 points, so "+3 with lower 95% > 0" needs a true effect of about 4 points from swapping 2–3 of 9 blocks under W4. That is implausible given the scale argument above.
4. **Scope.** "Can W and KV be allocated separately" is a separability test. That sits near the charter's §3 exclusion of additivity / decomposition analyses of the loss. This is not decisive here, because the test reads rank reordering, not a loss decomposition.

**Patterns:** `knob` (the win branch), `remeasure` (the loss branch, extending the Sobol/E-0037 finding to long-CoT), `measurement-only`.

**What it would contribute if it wins:** "KV-precision sensitivity for long-CoT should be calibrated on the weight-quantized model." That is incremental. If it loses: "W4 does not reorder KV block sensitivity on long-CoT." That confirms existing practice and the internal prior.

**Disposition:** REJECT as a standalone question. Fold the one useful piece into PI-6 at no cost: compute the PM-KVQ comparator's block sensitivities on the W-quantized model, teacher-forced on the same traces. That makes PI-6's strongest rival as strong as it can be, and it absorbs K1's win branch. If PI-6 finds a joint allocation beating knapsack + W4-calibrated PM-KVQ at equal peak memory, that is the coupling evidence this question was after.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "knob; remeasure; measurement-only", parent: "PI-6 (dense joint W + progressive-KV vs knapsack and PM-KVQ at equal peak memory, long-CoT; at gate)", nearest: "PM-KVQ arXiv:2505.18610 (Eq. 5 first-order Taylor block sensitivity, computed on the loaded model; KV-only experiments); KV Pareto arXiv:2512.01953; Liu et al. arXiv:2504.04823; internal analysis/v5 Sobol 0.99, E-0037 (kill, 0.998), G-0158, T-3 rival (a)", reason: "Win branch = calibrate the KV sensitivity on the W4 model instead of BF16, which PM-KVQ's gradient score already does on whatever model is loaded (a pipeline-order knob, one-directional, no joint allocator follows); loss branch re-measures the internal separability prior (Sobol 0.99 / 0.998) at a new length. Undecidable as registered: Spearman over 9 blocks puts nearly every outcome between win and kill; no BF16-vs-BF16 noise ceiling; traces differ between weight settings (confound); a +3-point pick gain from 2-3 binary block swaps on 300 items is below the paired SE. Fold into PI-6: calibrate the PM-KVQ comparator on the W-quantized model, teacher-forced on shared traces.", contribution: "If it wins: KV-precision sensitivity for long-CoT must be calibrated on the weight-quantized model (incremental); if it loses: W4 does not reorder KV block sensitivity, confirming current practice."}
```

Sources:
- [PM-KVQ (arXiv:2505.18610)](https://arxiv.org/html/2505.18610v1)
- [KV Pareto (arXiv:2512.01953)](https://arxiv.org/pdf/2512.01953)
- [Quantization Hurts Reasoning? (arXiv:2504.04823)](https://arxiv.org/html/2504.04823v2)
- [Not All Bits Are Equal (arXiv:2510.10964)](https://arxiv.org/html/2510.10964v1)
- [Quantized Reasoning Models Think They Need to Think Longer (arXiv:2606.00206)](https://arxiv.org/pdf/2606.00206)
