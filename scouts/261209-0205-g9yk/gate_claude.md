# Gate review: 1 candidate (K2)

I could only check the candidate against the indexes in this folder. The claim and graveyard index lists the claim IDs with short summaries, but most rows have no estimand text. There is no `HISTORY.md` or literature file, so I cite literature from memory and from the candidate's own sources.

## K2: Do earlier demonstration labels, carried into later demonstration states, explain a block-versus-dense allocation reversal on long-context ICL?

**Nearest published results**
- **Wang et al., "Label Words are Anchors" (EMNLP 2023, arXiv:2305.14160).** In shallow layers, demonstration information is gathered into label-word positions. In deep layers, the prediction reads from those positions. So it is already established that information travels between demonstrations and that labels steer which class is predicted.
- **Bertsch et al., arXiv:2405.00200, Figs. 8–9.** Encoding demonstrations in independent blocks almost matches dense encoding on Banking77. Its prediction for this setting: the paths between demonstrations add little on many-shot classification.
- **KVzap, arXiv:2601.07891, §3.5.** Expected Attention's apparent advantage comes from TREC, and the authors suggest "excess demonstrations" as the reason.

**Nearest internal records**
- **C-0147 / E-0055 (running).** Tests whether the knapsack's ICL advantage at 5.762 GiB comes from quantization acting as accidental contextual calibration.
- **G-0140.** TREC explained about 59–70% of the HELMET deficits.
- **G-0074.** FP16 ICL accuracy depends strongly on length (0.680 at 1K, 1.000 at 16K).
- **E-0035 / T-3.** Transfer of calibration across positions and lengths.
- **CHARTER §6.** The 38-versus-5 answer-identity observation and the label-renaming result.

None of these tests K2's splice intervention, so this is not a MERGE. The case against it is about value, not duplication.

**Strongest case against**

1. **The main prediction largely follows from how B and D are chosen (`cannot-fail`).**
   - B is chosen when later demonstrations cannot see earlier ones. D is chosen when they can. The only thing that separates the two procedures is whether later states carry information from earlier demonstrations.
   - If D actually beats B on fresh items, the most likely reason is that D keeps those carried-over states more accurate. Corrupting those states will then hurt D more than B almost automatically.
   - So a positive allocation-by-cache interaction mostly restates the selection setup. It does not test a separate mechanism.
   - The one prediction that goes further is that switched answers go to the donor class. But label-anchor aggregation (Wang et al.) already predicts that for any model that uses those paths. It does not say which allocation should win.

2. **The rival is a strawman (`strawman-rival`).**
   - Neither Bertsch nor KVzap says anything about allocation-specific effects of a cache splice.
   - "No transfer toward the donor class through later states" is not something any published account predicts. Label-anchor work predicts the opposite.
   - Beating this rival would not change anyone's belief.

3. **The splice creates an unnatural state.** The query sees early labels under the true mapping and later states built under a wrong mapping. How an allocation handles inconsistent caches is a robustness property. A difference there need not explain why D wins on clean, consistent prompts. The win rule's "erase or reverse" condition does not separate these two readings, because a sensitivity to conflicts can erase D's lead without causing it.

4. **The useful decision is a calibration setting (`knob`, `measurement-only`).**
   - The action that would follow is "calibrate allocations with dense encoding, not independent blocks". That is a choice of pipeline step for the calibration data.
   - A direct selection trial (dense-bank selector versus knapsack and grid at equal bytes) would make that decision whether or not this mechanism holds. The candidate itself says a win "does not itself establish a better selector".
   - It proposes no score for T-1 and no search method for T-2.

5. **It is a stratum of existing threads (`split`, `peripheral`).**
   - It covers one task family (ICL classification), one model and one length (64K). That is a slice of T-3's length-transfer question and of the ICL thread C-0147 already covers.
   - The ICL-advantage thread is already being tested in E-0055.
   - The project's main topic is T-4 (hybrid models), and this does not touch it.
   - G-0140 also warns that the ICL deficits concentrate in TREC, so any effect may be one task's quirk.

6. **Feasibility is not established, but that does not change the verdict.** The question only exists if dense and block calibration pick different allocations, and that has never been observed. Even if a disagreement exists, points 1–4 still hold.

**If it wins:** "In long-context ICL, compressed allocations differ in how well they keep label information that later demonstrations carry, so calibration has to use dense encoding." That is a statement about calibration protocol on one task family. A main-venue reviewer would call it incremental, and the selection trial would be needed anyway.

**If it loses:** The project would still have to choose a calibration encoding, and the same direct selection trial would decide it. Neither outcome changes what the project does next.

**Can the test decide?** About 400 balanced queries give roughly ±5 points of precision, so it is measurable. But the rival is not a real competing account, so a clean result separates nothing worth separating.

## Verdict

K2 is an **incremental** question, and the verdict is **REJECT**. If its block-versus-dense calibration concern matters, test it as a prospective selection arm under T-1 or T-3, not as a mechanism study.

```gate
gate:
- {id: "K2", verdict: REJECT, class: incremental, pattern: "cannot-fail", parent: "", nearest: "Wang et al. 2023 Label Words are Anchors (arXiv:2305.14160); Bertsch et al. arXiv:2405.00200 Figs. 8-9; KVzap arXiv:2601.07891 §3.5; C-0147/E-0055 (running); G-0140; G-0074; T-3", reason: "B and D are selected by whether later demonstration states can see earlier ones, so a positive allocation-by-cache interaction under a later-state splice mostly restates the selection setup; the donor-class prediction is already implied by label-anchor aggregation; the rival (no allocation-specific transfer) is not a published account (strawman); a splice with inconsistent early and later mappings measures robustness to conflicts, not the cause of the native ranking; the decision that follows (dense vs block calibration encoding) is a pipeline knob that a direct selection trial would decide regardless; no metric or search method follows; it is one ICL family, one model and one length (a stratum of T-3 / the C-0147 ICL thread) and does not touch T-4; and no block-versus-dense selection disagreement has been shown to exist.", contribution: "Best case: long-context ICL allocations differ in how well they keep label information carried by later demonstrations, so dense calibration encoding is needed. This is a calibration-protocol finding on one task family; a main-venue reviewer would call it incremental."}
```
