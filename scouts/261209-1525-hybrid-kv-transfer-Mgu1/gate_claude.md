I could not retire K2. K1 is a REJECT: its parent question is already answered.

**Records available.** The folder has no `HISTORY.md`. `knowledge/` holds only `claims_index.md`, with no graveyard or literature `.jsonl` files. So the "nearest internal" evidence below comes from the claims index, the graveyard summaries in that index, `experiments/index.md` and the candidates' own source notes. I could not open the cited arXiv passages, so the "nearest published" parts rely on the passages as the candidates quote them.

## K1: Does the recurrent state choose which stored record is current?

**Case against it**
- **The internal parent already answers the part that matters for quantization.**
  - C-0145 (refuted) asked whether quantizing the "address chain" produces wrong records.
  - G-0164 (from E-0047): 4-bit state produced 6 wrong records out of 200 (5 more than FP), against a 10% bar for reopening.
  - G-0169 (from E-0057): at 4, 3 and 2 bits with writeback, answers come out malformed (96–100%), not as wrong records.
  - So state quantization does not, in practice, make the model pick the wrong record. A positive result for "the state carries the record's identity" therefore gives the allocation question nothing to measure. The candidate's own `first_pass` admits the E-0057 constraint.
- **The test does not measure quantization.** It swaps the whole native-precision recurrent state from a different history. That perturbation is orders of magnitude larger than rounding error.
  - A win shows the state *can* steer which record attention reads. It does not show that 2–4-bit state error moves selection.
  - The bridge to allocation is a later, separate compression test. That makes this stage `measurement-only` and `peripheral` to the charter's goal of a metric or method for W/KV/state allocation.
- **The published rival.** arXiv:2612.01267 (as cited) reports that restoring historical keys recovers nearly all of the clean recall margin, so it predicts about zero transfer here. Either outcome is an interpretability fact about Qwen3.5-2B recall. Neither changes an allocation:
  - A loss (no transfer) confirms what G-0164/G-0169 already imply for allocation.
  - A win only "authorizes" a 4B compression test whose likely result, given G-0169, is malformed answers. That is the candidate's own stated exit.
- **Contribution if it wins:** "In a GDN hybrid, the recurrent state can redirect an attention read toward the most recent version of a record." That is an interpretability note. A compression reviewer would ask why it matters when quantization doesn't produce wrong records (G-0164).

**Verdict: REJECT.** Class: incremental (for this field; at best moderate as pure interpretability). Patterns: `peripheral`, `measurement-only`. Parent: C-0145 / G-0164 / G-0169.

## K2: Does an upstream GDN error last as long as the attention KV entries it corrupts?

**Case against it**
1. **A gradient-based allocator may already capture the KV path.**
   - Every path, including through the attention KV, is in GGA's end-to-end gradient weighting to first order. GGA is the comparator that beat DIR in E-0050 (G-0165).
   - So step 2's KV-exposure score can only beat the decay-lifetime family (PACE, the Gramian method, LoReS/DAMP/STEPQuant). Against GGA it is likely to tie.
   - The mechanism still has value: it explains the published layer-0 anomaly (half-life Spearman of −0.08 / +0.13) and shows that the retention term in lifetime allocators is wrong. But the method part of the contribution depends on beating GGA, and that is the result most likely to be absent.
2. **The release arm (b) partly holds by construction.** Once the state is put back on its FP trajectory, the KV cache is the only channel that can carry past error forward. So "persistence > 0" is close to guaranteed. The informative quantity is its size against the rivals' ~0 prediction. Its bar (lower bound > 0.3) does that.
   - **Settled from the design:** the release arm must replace the state with the FP trajectory's state, not just stop quantizing. Otherwise the residual decay of the state error contaminates (b).
3. **Practical stakes in the internal record are small.**
   - E-0049: state-bit allocation gains at equal bytes are about 0.007–0.009 NLL (pivoted GGA loses to uniform, no-pivot GGA wins).
   - If layer 0 holds 38–80% of the damage, "keep layer 0 at 8 bits" is a trivial rule that any sensitivity score finds.
   - Step 2 must show a pick that differs from what GGA plus layer-0 protection would choose, or it has no method value.
4. **Charter §3 (no loss decompositions).** The KV-cut / recurrent-cut splices are causal interventions, not an additive loss decomposition, so they are admissible. Fractions from the two cuts must not be summed or reported as shares that add up.
5. **The weight arm reuses E-0059's RTN configuration.** The user flagged RTN-based findings as RTN-specific until re-checked. It needs the calibrated (AWQ + GPTQ) weight path, or it should be dropped.

**Why it still passes**
- It is the first test that can tell three accounts apart on the same units:
  - KV storage: large KV-cut fraction and persistence.
  - Decay-lifetime (PACE / arXiv:2609.30950 / arXiv:2609.04098 impulse forgetting): KV cut < 20%, persistence ~0.
  - Residual position (arXiv:2611.38968): KV cut about 1/4, persistence ~0.
- At n = 64 the precision (±0.12 on the removed fraction) can resolve 0.40 vs 0.20.
- The gap is open in the literature map and is not answered internally. E-0058 only showed that upstream error sits in the stored K (key error 0.30 stays even under K8); it did not test lifetime or path.
- Contribution: "In hybrid LLMs, recurrent-state and weight sensitivity is set by how much downstream attention KV reads the error, not by the recurrence's decay. So lifetime-based state allocators miss the dominant term."

**Verdict: PASS for stage 1 (about 10 GPU-h).**
- Step 2 runs only on a stage-1 WIN.
- In step 2, GGA must be the main comparator, with PACE secondary.
- Step 2 must report whether the KV-exposure pick differs from GGA's pick at the same bytes. If it locks the same pick, the method claim is void, as with G-0166.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "peripheral, measurement-only", parent: "C-0145 / G-0164 / G-0169", nearest: "arXiv:2612.01267 §2.1/App. A.2 (historical-key restore recovers the recall margin); arXiv:2609.04434 §§4-5; E-0047 (G-0164), E-0057 (G-0169), C-0145 refuted", reason: "Internal records already show state quantization at 2-4 bits yields malformed answers or ~2.5% excess wrong records, not wrong-record selection (G-0164, G-0169, C-0145 refuted). A native-precision whole-state swap is a perturbation orders of magnitude larger than rounding, so a win shows the state CAN steer reads, not that quantization does; the allocation link is deferred to a compression test the candidate itself expects may yield only malformed replies. Either outcome is an interpretability fact that leaves the W/KV/state allocation unchanged.", contribution: "In GDN hybrids the recurrent state can redirect an attention read to the most recently committed record (interpretability; no allocation consequence given G-0164/G-0169)."}
- {id: "K2", verdict: PASS, class: moderate, pattern: "", parent: "", nearest: "arXiv:2611.38968 layer sweep (layer-0 state = 38%/80% of summed damage; half-life Spearman -0.08/+0.13; position explanation untested); arXiv:2609.30950 Gramian, arXiv:2610.29545 PACE, arXiv:2609.04098 impulse forgetting; E-0058 (attention-input key error 0.30 survives K8), E-0050/G-0165 (GGA > DIR), E-0049 (state-allocation gains ~0.01 NLL)", reason: "Causal splices on the same documents separate three published accounts (KV storage vs decay-lifetime vs residual position) by more than the stated noise (±0.12 vs predicted 0.4 vs <0.2). The open gap is confirmed and not answered internally. Conditions: the release arm must restore the FP-trajectory state, or persistence is contaminated; cut fractions must not be summed (CHARTER §3); the weight arm moves off RTN to the calibrated path. Step 2 must use GGA as the primary comparator, because end-to-end gradients already include the KV path to first order; a KV-exposure score that locks the same pick as GGA (or as simply protecting layer 0) has no method value.", contribution: "Recurrent-state and weight error in hybrid LLMs does its damage through the attention KV entries it corrupts and lasts as long as they do, not for the layer's decay half-life, so decay- or lifetime-based state allocators (PACE, Gramian, DAMP) miss the dominant term."}
```
