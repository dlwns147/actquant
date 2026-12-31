# Read-only audit

**The prompt discrepancy is real. The larger problem is that the experiments compare substantially different implementations of several methods at once.** The results can describe those implementations, but cannot establish the benefit of allocation alone or superiority over the published methods.

I traced the launcher substitutions, inspected the original implementations and papers, and checked the saved specifications and existing execution logs. Nothing was changed and no GPU job was started. File references below are relative to E-0194/code unless otherwise indicated.

## Findings, most serious first

**1. The recurrent-state algorithms differ fundamentally.** Qwen’s native recurrence decays the matrix, applies the delta update and reads it (`modeling_qwen3_5.py:518–536`). Current G instead accumulates eight writes, stores BF16 keys, FP8 values with FP16 scales and separate gates, reconstructs the read through backward transitions, then folds the ninth write at full input precision (`kern300.py:63–74,107–145`). Width changes force early folds (`fill300.py:150–158`). H, A, I, N and static G use rolling pure writes, FP8 vector pairs and matrix rounding **every token** (`joint166.py:13–18`, E-0187/codeq/`gdn126s.py:261–299,344–345`). G also gets dithering and read-shaped rounding, although its fold correction coefficients are zero (`kern300.py:30–42`, `kern183.py:245–260`).

Potentially very large advantage to G. Cross both allocation policies with identical write and rounding rules.

**2. Prompt state is already compressed.** E-0187/`env187.sh:4–5` enables E-0176/`chunk169.py:18–33`, which replaces carried state with its reconstruction every 128 tokens. Native Qwen carries unquantized state (`modeling_qwen3_5.py:444–465`). [GGA+PW, Appendix B.4](https://arxiv.org/html/2610.39931v1) starts decoding from ordinary prefill with an empty queue. Current G starts at eight bits, H at its fixed five-bit-average plan, static G at its final widths. Uniform U escapes intermediate rounding (`joint179u.py:6–11`, E-0187/`br184b.py:39–46`).

Potentially large disadvantage to low-width baselines. Encode once at prompt end for everyone.

**3. Prompt attention.** `win179.py:100,118–124` reconstructs earlier K from token 129 onward and V from token 257 onward. Static arms start at two bits, dynamic and PM arms at four. Both originals use incoming prompt tensors directly (`KIVI/models/llama_kivi_original.py:191–219`, `search/model/KIVICache.py:893–911`). This particularly disadvantages static arms on long prompts. The repair addresses this.

**4. The published baselines are adaptations.**

- GGA’s gradient-error cost is recognizable (E-0128/`calib152.py:35–51`), but `mk214.py:11–16` and `sched179.py:104–115` admit three bits, omit the paper’s 32 FP16 pivots and use different budget constraints. Potentially substantial baseline degradation. Restore [the published allocation and pivots](https://arxiv.org/html/2610.39931v1) alongside the adapted baseline.
- PM uses the requested 4→3→2 ladder, equal final two-bit layer budgets and synchronized reductions (`ref172.py:10–14`, E-0198/`joint140h.py:52–55`, `mk214.py:23–27`). It lacks [PM-KVQ’s](https://arxiv.org/html/2505.18610v1) sensitivity allocation, positional calibration and original halving schedule. `pkv179k.py:21–23,57–63` reconstructs, merges adjacent levels at their midpoint and requantizes, unlike Equation 3’s range-preserving shift. Dynamic arms share this conversion but choose individual heads and roles (`joint164.py:17–34`). Likely favors dynamic allocation. Report and test both versions.

**5. KV implementation and accounting.** The post-write window actually agrees with both originals at residual length 128 (`KIVICache.py:1005–1036,1180–1208`, `pkv179k.py:153–189`). However, all tested arms use question-dependent signed Hadamard rotations, including BF16 residuals, and packed FP32 arithmetic with BF16 extrema (`win179.py:22–45`, `pkv179k.py:17–20`, `attn179k.py:117–124`). Original KIVI is unrotated and stores scale/minimum; search rotates around fake quantization (`kv_rotation.py:97–102`, `new_pack.py:295–301`). PM alone protects token zero. Rotation may materially help low bits. Share the original codec and independently vary sink protection.

The ledger charges 4 MiB for actual 8 MiB rings and full unfinished V pages (`pkv179k.py:195–203`). Convolution remains BF16, with a fused update (`convk126.py:16–51` versus model lines 234–237), outside that ledger. Report physical and logical costs separately.

**6. Other asymmetries.** M gets compensation, prompt scaling and thinking-dependent attenuation; N does not (`joint184.py:8–11`, `joint166.py:31–48`). Current G disables attenuation (`joint187.py:13–15`). Falcon/Nemotron use ordinary prefill, dense simulated caches, Mamba recurrence, FP8 writes including the ninth by default, optional exact ninth/reset controls and forced-token KL (`hy322n.py:67–71,159–183`, `hy348.py:72–80,145–171,198–214`). These are materially different experiments. Match interventions and evaluation protocols before transferring conclusions.

## Repair and frozen test

`kp353/win179.py:120–126` correctly restores exact causal KV reads. State compression remains. `refill179k.py:6` overwrites `kivi353.py:6`’s resume marker, although `run179k.sh:9` disables reuse.

I verified all four renamed specification pairs match otherwise. **The static comparison is confounded.** Old `q179a60G0.log:329–334` and `G1.log:341–346` used unpacked storage and 50 slots. `k353.sh:11–15` selects packed storage and defaults to 100. Rerun both conditions identically. The counter comparison also includes different achievable lengths, 10,880 versus 9,984 steps. `read353.py:8–11` usefully measures shared coverage too. The frozen thresholds cannot establish equivalence or validate untested arms. No repaired outputs were available to verify.

## Why this survived

Runtime source rewriting propagated inherited assumptions. The checks validated internal consistency against `ref179.py:5–15`, which implements the same assumptions.

**One mechanical gate:** reject every experiment unless its fully patched driver passes differential replay against independent upstream implementations at boundary lengths 127–129 and 255–257, width changes and queue evictions, comparing prompt logits, recurrent and convolution states, cache contents and bytes, with only explicitly declared experimental differences permitted.