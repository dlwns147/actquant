# Re-gate of K4 (unchanged, value split, last repair)

**Verdict: REJECT, incremental, `repair: settled`, no first test.** Both gates rejected K4 on design. They split on value: the other gate rated it strong, I rated it incremental. The other gate's own derivation shows that K4's selector can never pick a plan that direct rollout selection would not also pick, and it costs more. So the field decision the other gate names cannot go K4's way, which retires the question rather than sending it to a test.

## 1. The other gate's field decision, answered against its own evidence

**What the other gate says is open:** *"Can restored-suffix selection improve the accuracy obtained per calibration GPU-hour over direct all-low-bit rollout selection and Eq. 8 for legal individual-head plans?"*

**The other gate's own derivation:** *"|R−Q| ≤ d exactly. If R_A−R_B > d_A+d_B certifies the ordering, Q_A > Q_B already holds on those draws. Certifying the winning plan against every alternative thus also identifies the direct empirical winner using the primary branches alone."*

I checked that against K4's text, and it holds on K4's own units, cost and rule:

- **The bound is exact.** K4 runs one shadow (restored) suffix per primary run and measures the discordance d on those same coupled runs ("one shadow suffix per run"; "absolute score bias is bounded by the coupled terminal score discordance"). So |R_i − Q_i| ≤ d_i holds run by run, and it holds for the averages too.
- **So a certified pick is always the direct pick.** If A is certified against every rival B, then Q_A − Q_B ≥ (R_A − R_B) − (d_A + d_B) > 0. A is therefore the argmax of the primary-branch accuracy, which is exactly what direct selection picks on the same 128 prompts.
- **An uncertified pick falls back to the rival.** The win rule says "Otherwise keep Eq. 8 or direct selection."
- **The cost is never lower.** Restoration adds up to 8.39M shadow decode evaluations on top of the primary branches, which direct selection already pays for.

Across every outcome, then, K4 either picks what direct selection picks, at up to twice the development decode cost, or it hands the choice back to Eq. 8 or direct selection. Neither outcome changes the decision "spend calibration compute on restoring from closure versus direct rollout." This is a decision neither outcome changes, shown by derivation on K4's own units and selection rule, so it is settled.

**The other gate's design asks a different question.** Its first test drops the certificate and asks whether branching from closure checkpoints reduces estimation variance enough to pay for itself. That is a sampling-efficiency question about choosing among four prespecified plans. Under the ordinary rubric, choosing among existing configurations is incremental, and the original root question (ranking plans by recoverability versus gradient costs) does not need it. So I leave `design` empty.

## 2. Status of each objection

| Objection | Status | Clause that exposes it | Decision it reverses |
|---|---|---|---|
| A certified pick always equals the direct empirical winner, at extra cost (dominance) | present earlier, first raised now (by the other gate) | K4 win_kill: "Advance only when the development rank is certified … with direct selection achieving no higher observed accuracy" | Spending calibration compute on restored-suffix selection: it cannot beat direct selection |
| Failures here are mostly non-closure, so the score collapses toward dev-rollout accuracy (E-0142: 63.2% cap hits at 7 MB; G-0171) | still open | "Absorbed trajectories keep their actual score" | Same direction as the row above |
| Head-group decision unit, which the user rejected (D-129) | still open | contribution: "select head-group widths" | Fixable by switching to individual heads, so not the blocker |
| Rollout-based scoring departs from the user's proxy rule (D-126: JSD, 128-token chunked forward) | still open | poc: rollouts to 16,384 on 128 prompts per plan | Process only, not the blocker |
| Multiplicity and cost: a fourth held-out pick brings the total to about 42.99M evaluations (~19.9 GPU-h), and the two-rival half-width is ~5.6 pt (other gate) | still open | arithmetic | A test objection only, not the blocker |

**The one that would still block if the others were fixed:** the dominance derivation. Moving to individual heads, separating the diagnostic samples and adding a matched-cost direct arm do not change the fact that any certified pick is the direct argmax.

## 3. accept_if

This is the last repair. I rate K4 incremental, and nothing that keeps the same arms, units, endpoint and budget can get past the dominance result, so `accept_if` is empty.

```gate
gate:
- {id: "K4", verdict: REJECT, class: incremental, pattern: "cannot-fail", parent: "", missing: "", searched: "2026-12-17 (reused from this conversation): abs arXiv:2611.21946; 'quantized reasoning model forced answer probability after thinking early exit predict accuracy select quantization configuration recurrent state'; internal E-0142, G-0171, E-0073, D-126, D-129. No new component in the revision, so no new search.", nearest: "arXiv:2611.21946 (commitment vs verdict; no quantization or configuration selection); arXiv:2612.12491 (forced-answer probes to shorten quantized traces; no plan selection); arXiv:2610.39931 Eq. 8; internal E-0142 p1 (63.2% cap hits at 7 MB), G-0171 (losses are unfinished thinking).", shown: "By K4's own coupling (one shadow suffix per primary run), |R_i - Q_i| <= d_i holds run by run. A certified ordering R_A - R_B > d_A + d_B implies Q_A > Q_B on the same draws, so every certified pick equals the direct empirical winner on the primary branches. Uncertified cases revert to Eq. 8 or direct selection by K4's own win_kill.", open: "None for K4 as posed. Whether branching from closure checkpoints reduces estimation variance per GPU-h is a different, sampling-efficiency question about choosing among prespecified plans.", reason: "Value split answered: the other gate's open question ('improve accuracy per calibration GPU-hour over direct all-low-bit rollout selection') is decided by its own derivation applied to K4's units and rule. A certified pick is always the direct argmax, and it costs up to 8.39M extra shadow decode evaluations. An uncertified pick hands the choice back to Eq. 8 / direct selection. No outcome changes the decision to spend calibration compute on restoration instead of direct rollout. Also still open: non-closure dominance (E-0142 63.2% cap hits; 'absorbed trajectories keep their actual score'), head groups (D-129), and rollout proxy vs D-126. Blocking objection: the dominance derivation.", contribution: "None that survives: win = the same pick as direct rollout selection at higher cost; loss = direct selection or Eq. 8 kept. A reviewer would call this selection among configurations.", repair: "settled: other gate's derivation on K4's coupled units: |R-Q| <= d exactly, so R_A-R_B > d_A+d_B implies Q_A > Q_B on the same draws; certified pick = direct empirical winner on primary branches; uncertified falls back to Eq. 8 / direct (K4 win_kill). The decision cannot change under any outcome at K4's units, endpoint and cost.", accept_if: "", design: ""}
```

```searches
searches: []
refs: []
papers: []
```
