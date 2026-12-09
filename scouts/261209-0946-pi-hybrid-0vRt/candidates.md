# Candidates (batch 261209-0946-pi-hybrid-0vRt; order random; source hidden)

## K1
- title: In a GDN hybrid, is the 3-bit weight collapse of multi-step reasoning (GSM8K) caused by error in the state-writing projections (GDN in_proj_qkv / in_proj_z and attention q/k/v) rather than in the MLP and output projections, so that a component-split 3.x-bit allocation keeps reasoning where uniform W3 loses it?
- root_question: E-0061 (Qwen3.5-2B, standard AWQ+GPTQ g128, gates BF16): uniform W3 keeps retrieval (MK-NIAH 16K 0.97, lookup 8K 0.87) but GSM8K falls from 0.365 to 0.010 (186/200 hit the 4096 cap: runaway reasoning), while W4 keeps 0.295-0.330. Retrieval reads stored content once; reasoning re-reads self-generated content through the recurrent state at every step. Hypothesis: the reasoning collapse is set by error in what gets WRITTEN into memory (state/KV writers), which compounds over generated steps, not by per-token computation error (MLP, out_proj), which does not compound. If true, the bit menu for hybrids must be split by role (writer vs compute), which no hybrid quantizer (HybridQuant, Quamba, W4A16 releases) does.
- contribution: A role-split rule for sub-4-bit hybrid weights with a mechanism (compounding through memory writes) and a direct test; if it holds, a ~3.3-bit hybrid keeps GSM8K near W4, i.e. the first usable 3-bit regime for GDN hybrids at equal bytes; if it fails (MLP carries it), the hybrid W allocation question reduces to the Transformer one.
- source_type: pi (E-0061 matrix; E-0057: state write errors break the model; E-0059: early GDN layers carry RTN damage)
- thesis: T-4
- hypothesis: Writer-W4 / compute-W3 (writers = GDN in_proj_qkv, in_proj_z and attention q/k/v at 4 bits, MLP + out_proj/o_proj at 3 bits; ~3.25 avg bits) keeps GSM8K >= 0.25 (cap hits <= 1.3x the W4 level), while the byte-matched reverse split (writers W3, compute W4 + extra to match bytes) falls below 0.10; the excess GSM8K cap-hit rate tracks writer bits, not compute bits.
- rival: Damage is proportional to bytes removed (MLP holds ~2/3 of linear bytes), so the reverse split (MLP at 4) is the better one, or both splits land between W3 and W4 in proportion to their byte share.
- estimand: Paired GSM8K accuracy (completed answers; cap hits reported) and MK-NIAH 16K / lookup 8K of the two byte-matched splits vs uniform W3 and W4, on fresh items (seeds not used in E-0061).
- poc: Qwen3.5-2B, E-0061 r2 W4/W3 weight files (no new quantization: mix per module), state S8EF, KV BF16. Arms: writer4/compute3, writer3/compute4 (byte-matched to the first by setting the last k MLP layers to W4 or W3), uniform W3, uniform W4. 200 fresh GSM8K items, 4096 cap, + 100 MK-NIAH 16K. ~3 GPU-h on 2-3 GPUs.
- win_kill: Win: writer4/compute3 - writer3/compute4 >= +0.15 on GSM8K (lower 95% > +0.08) and writer4/compute3 >= 0.25. Kill: difference < +0.05 (upper 95% < +0.10), or writer4/compute3 < 0.10.
- cost: ~3 GPU-h.

## K2
- title: For a GDN hybrid, does a per-layer weight allocation solved on damage measured at the deployment length (32K) beat the same solver fed damage measured at the usual calibration length (2-4K), at equal bytes, on 32K retrieval?
- root_question: Every mixed-precision allocator (and every hybrid quantizer) measures per-layer sensitivity on 2-4K calibration text and deploys the result at any length. In a hybrid, a GDN layer's error is written into a state with a learned decay horizon and early-position errors are kept by attention KV caches, so per-layer damage may scale differently with length per layer. The method question is only whether length-matched calibration changes and improves the allocation; no mechanism claim is registered.
- contribution: If it wins, a concrete rule for hybrid allocators (calibrate at deployment length; cost: one damage map per target length) with a measured gain; if it ties, short calibration is safe for hybrids, removing a confound from T-4 allocation work.
- source_type: pi (third form of FwXU K1 / lus3 K1 after Codex REJECTs: the path mechanism is dropped; the registered outcome is the allocation comparison itself)
- thesis: T-4, T-3
- hypothesis: The two knapsack allocations (menu {4,3} per decoder layer and per role, 3.5 avg bits, same solver) differ in >= 3 layers and the 32K-calibrated one is >= 5 points better on MK-NIAH 32K and lookup 32K (pooled, paired).
- rival: Damage ranks are length-stable (gates forget; outliers set damage): the allocations differ in <= 1 layer or tie within 2 points.
- estimand: Paired accuracy difference (32K-calibrated minus 4K-calibrated) on 200 fresh 32K retrieval items (100 MK-NIAH, 100 lookup); number of differing layers.
- poc: Qwen3.5-2B, E-0061 W4/W3 files; damage = output KL of single-layer W3 swaps on 32 dev documents at 4K and at 32K (last-1K positions); knapsack at 3.5 bits; evaluate both on fresh 32K items. ~4 GPU-h.
- win_kill: Win: >= 3 differing layers and pooled gain >= +5 points (lower 95% > 0). Kill: <= 1 differing layer, or |gain| < 2 points with upper 95% < 3.
- cost: ~4 GPU-h.
