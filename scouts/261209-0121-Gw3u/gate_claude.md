I reviewed both candidates against the project records. **K1: PASS, but only with a design change** (class moderate). **K2: REJECT** (class incremental). The literature check found head-level precision only for the KV cache, never for the Q/K projection weights.

## K1: copy failures traced to W_q/W_k of a few retrieval heads

**Nearest work.**
- **Internal:**
  - E-0044 / C-0144 (refuted) and G-0167: byte-matched restores of targeted parts of the key cache recover at most 26% (upper 95%) of copy divergences.
  - G-0144: restoring q/k "also changed the AWQ scale tuple".
- **Published:**
  - Wu et al. 2024 and HeadKV (arXiv:2410.19258): a sparse set of "retrieval heads" handles long-context recall, so their KV-cache budget is allocated per head.
  - TurboAttention (arXiv:2412.08585): head-wise 2/4-bit KV precision chosen by sensitivity.
  - arXiv:2606.21249: retrieval heads are about 95% stable under 8-bit quantization (86 of 91 shared), and removing them eliminates recall entirely in one model.
  - None of these assigns head-wise precision to W_q/W_k.
- **What they predict:** recall is localized to a few heads, so localization itself is not new. The open part is whether the damage comes in through those heads' **weights** or through their **cached keys**.

**Is it a MERGE?** No. G-0167 only allows reopening for a *key-cache component* that recovers ≥0.5. K1 proposes a different mechanism: weight error in a few heads, a term C-0144 never tested. It is a descendant of E-0044, but not a split of it.

**Case against it:**
1. **The rival is a strawman.** E-0044 already measured byte-matched targeted key restores at 0.217, so "channel protection ≤ 0.25" mostly re-measures a known number. The strongest same-byte rival is HeadKV/TurboAttention-style protection of **the same 16 heads' key cache** (FP16 keys for those heads). That arm separates "these heads' weights" from "these heads' cache". Without it, the claim "not stored-key precision" cannot be tested.
2. **The record contradicts the framing.** In E-0044 the full FP16 key cache recovers 0.52–0.56 and FP16 W_q/W_k recovers 0.60–0.67. Both paths repair about half the events and probably the same ones. So the evidence supports "both paths", not "rather than".
3. **W_k error reaches the stored keys.** An FP16 W_k changes the keys written to the cache. The weight path and the key path are only separable by also running W_q-only and W_k-only restores.
4. **The AWQ scale confound (G-0144).** AWQ shares input scales across the q/k/v projections. A head-local restore must keep the shared scale tuple and V unchanged, or the arm measures a re-scaling.

**If it wins:** "Copy failure on json_kv under joint W+KV quantization enters through the Q/K weights of about 16 retrieval heads, not through their cached keys. So bytes should go to those heads' weights, which no KV-side head method does." That would be a real allocation rule for the benchmark where the knapsack gains +19.
**If it loses:** a head-local or distributed answer still decides which form the copy score takes.

**Can the test decide?** Yes. There are 301 events, the standard error is about 0.03, and with the head-matched cache arm the rival predicts a different number on the same events. The secondary ranking over 40 pool configurations reuses an over-used panel. It can reject but not adopt.

**Conditions for PASS:** add the head-matched key-cache arm, plus W_q-only and W_k-only arms. Keep the AWQ scales fixed. Identify the heads in FP16 on task-format inputs that are not verdict items. The win condition becomes beating the head-matched cache arm by ≥ 0.15.

## K2: does a compressed model that abstains on Qasper still have the evidence?

**Nearest work.**
- **Internal:** the charter records bare "unanswerable" on Qasper at 4.548 GiB, 60 of 178 for the knapsack, and Qasper −10 for the knapsack at that budget. G-0141 is that 4.548 trade. The charter's weak list (2b) excludes verdict diagnostics with no metric downstream.
- **Published:** the hidden-knowledge literature (e.g. Orgad et al. 2024, "LLMs Know More Than They Show") already establishes that models often hold an answer they don't emit. The cited emnlp-main.549 shows a cue can trigger abstention on questions the model had solved. The candidate's own findings-emnlp.197 shows context edits shift Qasper abstention. Together they already predict that some refusals are recoverable. A one-token mask adds no new mechanism.

**Case against it:**
1. **The phenomenon was only seen in an arm the project may not use.** The arm with 60 refusals is the knapsack, and the charter forbids using knapsack allocations except as an unchanged comparator. The knapsack-independent arm (s0le) had 4 refusals. Two fresh independent allocations will probably resemble s0le, so discordant both-version refusal pairs may number near zero. The design admits "the eligible count is unknown", and the records already suggest it is small.
2. **Synthetic templates may not trigger the behavior.** 16K scientific templates with swapped values are not Qasper, so they may not reproduce the abstention that moves Qasper F1. Any result would not transfer to the benchmark.
3. **No metric or method follows from it** (measurement-only). A win leads only to *another* trial. Abstention is already one of the charter's named per-benchmark mechanisms, so the score will model the abstain decision either way. The outcome changes, at most, one sub-term of one LongBench task at the one budget where the knapsack already loses. That is peripheral to beating the knapsack at 5.155/5.762.

**Best contribution I can write:** "Under compression, some Qasper refusals hide recoverable answers." A main-venue reviewer would call that incremental given the hidden-knowledge literature.

**Verdict:** REJECT. If the PI wants abstention covered, test a scored abstain gate directly inside a T-1 per-benchmark score trial instead.

```gate
gate:
- {id: "K1", verdict: PASS, class: moderate, pattern: "strawman-rival", parent: "", nearest: "E-0044, C-0144 (refuted), G-0167, G-0144; HeadKV arXiv:2410.19258; Wu et al. 2024 retrieval heads; TurboAttention arXiv:2412.08585; arXiv:2606.21249; arXiv:2604.01094", reason: "New term (head-local weight error) that C-0144/G-0167 never tested, so not a MERGE. But the registered rival (channel key protection) was already measured at 0.217 in E-0044; the strongest same-byte rival is HeadKV-style FP16 key cache for the SAME 16 heads. E-0044 shows full FP16 keys (0.52-0.56) and FP16 W_q/W_k (0.60-0.67) each recover about half, so 'rather than' is unsupported until heads are matched. PASS only with: a head-matched key-cache arm, W_q-only / W_k-only arms (W_k error reaches stored keys), AWQ scale tuple held fixed (G-0144 confound), heads identified on non-verdict inputs, and the win = beat the head-matched cache arm by >=0.15.", contribution: "Under joint W+KV quantization, json_kv copy failures enter through the Q/K projection weights of ~16 retrieval heads rather than their cached keys, so mixed-precision allocators should give bytes to those heads' weights, which no head-level KV method (HeadKV, TurboAttention) does."}
- {id: "K2", verdict: REJECT, class: incremental, pattern: "measurement-only", parent: "", nearest: "CHARTER s6 (knapsack 60/178 bare 'unanswerable' on Qasper at 4.548 vs s0le 4), G-0141; Orgad et al. 2024 'LLMs Know More Than They Show'; ACL 2026.emnlp-main.549; ACL 2024.findings-emnlp.197", reason: "Recoverable refusals are already predicted by the hidden-knowledge and abstention literature; a one-token refusal mask adds no mechanism. The only arm showing mass refusal is the knapsack, which the charter forbids using; the knapsack-independent arm had 4/178, so eligible discordant pairs among fresh independent allocations are likely near zero, and synthetic swapped-value templates may not reproduce Qasper abstention. Either outcome only leads to another trial, about one sub-term of one LongBench task at a budget off the 5.155/5.762 targets; abstention is already a named per-benchmark mechanism in the charter.", contribution: "Under compression, some Qasper refusals hide recoverable answers (incremental given the hidden-knowledge literature)."}
```

Sources:
- [HeadKV: Not All Heads Matter (arXiv:2410.19258)](https://arxiv.org/html/2410.19258v4)
- [TurboAttention (arXiv:2412.08585)](https://arxiv.org/pdf/2412.08585)
- [Does RoPE Prevent or Degrade Retrieval Heads? (arXiv:2606.21249)](https://arxiv.org/pdf/2606.21249)
- [HyQuant (arXiv:2608.27875)](https://arxiv.org/pdf/2608.27875)
