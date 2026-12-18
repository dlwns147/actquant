## K2
- title: A closed-loop stability screen as a step added to state allocation, contested against the frozen best plan and a live-readout-error control at 7 MB
- root_question: With the PW-S8 codec and 7.00 MB fixed, should state allocators add a check that flags head-widths whose quantized state drifts away from fp32 under the whole plan's own closed loop on forced non-benchmark text? Two conditions decide it. (i) The screened Eq. 8 DP must beat the same number of width raises chosen by live post-norm readout error (C_w) by ≥4 MATH points. (ii) The screen must lift the best frozen 7 MB plan by ≥3 points. If either holds, allocators add the screen; if neither does, the E-0142 blow-up is retired as an allocation signal.
- contribution: Some low-width heads under max-scale re-encoding drift away from their fp32 state only inside the full quantized plan. If a plan-conditioned stability screen picks better width raises than C_w and improves even the best frozen plan, then state allocators (GGA+PW, PACE, STEP) gain a cheap closed-loop step that their reference-trajectory costs lack. If it does neither, the drift is a harmless artifact of the RMS-normalized readout and allocators can ignore it.
- source_type: bridge (our observation x a paper's account)
- source: (1) E-0142 p1: under P52DB7, GDN layer 22 head 16 (26 of 32 heads in that layer at 2 bits) has a median norm 3,824× fp32 at token 4,096, and it is the same head in 98.5 % of traces. Without it there is no question. (2) pi_facts, E-0154 p1 table: across 20 stored plans the width of that head does not follow accuracy (2 bits in P73HX1017 at 55.8 %, 6 bits in P138C at 27.9 %), and its norm was measured under P52DB7 only. Without it a plan-independent screen would look sufficient; this fact forces the screen to be plan-conditioned. (3) Code fact, modeling_qwen3_5.py 587/734: the per-head RMS readout hides any radial error at the step it occurs, so a blow-up can be harmless. Without it the rival "harmless" loses its basis. (4) arXiv:2610.15139 §5: the scale fed back from the state is the published cause of norm runaway, and norm stability and functional loss can be separated. Without it the drift has no mechanism in the deployed codec family. (5) arXiv:2610.39931 §4.3.2: PW-S8 re-encodes with a scale taken from current values, so that feedback is present in our codec. arXiv:2611.12127 and arXiv:2611.38968 (frozen writes) are dropped from the source: they changed neither question, rival nor test.
- first_pass: Stage-2 candidate K2 (lead L2). Changes: the screen is now plan-conditioned; the matched-count control ranks heads by C_w instead of Eq. 8; P73HX1017 is a deployment comparator, with and without the screen; my claim that Eq. 8 gives radial error zero price is withdrawn.
- thesis: G-80 state model, frontier state rows 1–3, open item (b) scale–state feedback: does closed-loop drift add information that reference-trajectory costs (Eq. 8) and the live readout error (C_w) do not?
- hypothesis: **Screen.** Plan-conditioned drift D_h(b | P) is computed on a whole-plan forced-token replay of plan P with W4 + K3 + PW-S8, over 24 non-benchmark DeepScaleR traces (p76), with an fp32 shadow state per head. D_h is the slope over t ∈ [2K, 16K] of log(‖Ŝ_t‖ / ‖S_t‖). A head-width is unstable if D_h > 0 with a 95 % lower bound above 0 across traces. A falling fp32 denominator counts as drift: a quantized state that does not decay while the reference does is the same closed-loop failure.

**SDP.** (a) Run the Eq. 8 DP. (b) Replay the resulting plan. (c) Forbid the unstable head-widths and run the DP again. Repeat until no head is unstable, or for at most 3 rounds. Eq. 8 costs are unchanged.

**Screen applied to a frozen plan, H+S.** Raise every unstable head of P73HX1017 one width step. The bytes come from the heads with the lowest Eq. 8 cost that stay stable when lowered, checked by one replay.

**Prediction.** Drift is plan-dependent: head 22/16 drifts under P52DB7 but not under P73HX1017. The best plans hold fewer unstable head-widths than the worst ones.

**Second mechanism, rejected.** A zero-byte norm control, the scale ceiling of 2610.15139, is weaker: it changes the codec, which the user fixed, so it can only serve as a diagnostic.

**Correction.** Eq. 8 does price radial error, because ‖G⊙ΔS‖² is not zero when GᵀS = 0 (objection). Its gap is that it prices single writes at the fp reference and so cannot see the accumulated closed-loop drift.
- rival: **Directional-damage rival (objection 1).** The screen only proxies directional rounding error. A C_w-ranked lift of the same number of heads then matches SDP. Excluded outcome: SDP − C′ ≥ +4 while the rival holds.

**Deployment rival (objection 2).** The frozen P73HX1017 (55.8 %) ships at 7 MB at zero build cost. It is ineligible only as a benchmark-free method: it was built after accuracy was seen (G-89), and recreating it costs accuracy runs. Using it costs nothing, so it is the deployment bar.

**Method incumbent.** The Eq. 8 DP, P52DB7, 46.7 %. The published GGA+PW rule (24.2 % near 4.45 b/value, E-0136) is weaker and only reported.
- estimand: Two paired MATH dev accuracy differences on the same items and seeds: SDP − C′, and H+S − H.
- poc: **Step 0** (feasibility, about 3–4 GPU-h). Run D_h for every head on whole-plan replays of P52DB7, P73HX1017, P69HG7, P56GC7 and P64JD7, using the E-0155 p2 replay harness with norm logging added. Stop rules:
  - If no plan has an unstable head-width, KILL before any accuracy run.
  - If P73HX1017 and P69HG7 hold as many unstable head-widths as P56GC7 and P64JD7, KILL.
  - If P73HX1017 has none, drop the H+S arm (S changes nothing there) and record that the best plan is stable.

Missing feasibility fact: whether the E-0154 C_w table exists per head and width at 2–3 bits. Check its arrays first. If it does not, build it with the E-0154 harness (about 2 GPU-h).

**Step 1** (premise and cause). This is the check E-0142 names: P52DB7 with only head 22/16 at 16 bits from the start (+28 KiB, 0.4 % of bytes, used as a diagnostic). Control: a stable 2-bit head of the same layer at 16 bits. Radial oracle (diagnostic only): rescale head 22/16's quantized state to the fp32 shadow norm after each re-encode, keeping its direction. Run on 120 dev items × seeds 6–9.

**Step 2** (contest). Arms:
  - A = P52DB7 (stored)
  - SDP
  - C′ = Eq. 8 DP with the same number of 2→3 raises chosen by C_w, at equal bytes
  - H = P73HX1017 (stored, seeds 6–9)
  - H+S

Run seeds 6–9, then replicate all arms on seeds 10–13. Scorer finalize87, cap 16,384, W4 + K3. Report cap rate. Packed peak and throughput are checked once for each new arm.
- win_kill: Two decisions, each settled by its own contrast.

**D1, benchmark-free allocator.**
  - WIN if SDP − C′ ≥ +4 and SDP − A ≥ +5, each with a pooled paired 95 % lower bound > 0. The screen enters the state model's allocator.
  - KILL if SDP − C′ < +2. C_w ranking takes the screen's place, or Eq. 8 if C′ − A < +2.
  - Otherwise inconclusive, and the incumbent stays.

**D2, what ships at 7 MB.**
  - If H+S − H ≥ +3 with lower bound > 0, ship H+S. The screen then improves even the best frozen plan.
  - If the H+S − H interval lies within ±3, call it a tie and ship H (no build cost).
  - If SDP ties H (|SDP − H| < 3, interval inside ±3), ship SDP, because it transfers to other budgets and models and H does not.
  - If H beats SDP by ≥ 3 (lower bound > 0), ship H at this operating point only and keep the D1 outcome for other budgets.

**Full retirement.** If both SDP − C′ < +2 and H+S − H < +2 hold, the stability screen is retired for PW-S8 at 4.45 b/value.

**Counterexample checks.**
  - Directional rival true: SDP 53.0, C′ 52.6, A 46.7. D1 fails because SDP − C′ = +0.4. C′ or Eq. 8 is chosen and nothing wrong ships.
  - Objection 2: H 55.8, SDP 53.0, H+S 55.6. D2 ships H, and D1 still asks for SDP − C′ ≥ +4 before the screen becomes a method.

Margins: +4 is about 2.5 pooled SE. +3 is about 1.9 SE. +5 is about 2/3 of HG7 − DB7.
- secondary: (1) Step 1: the 16-bit head versus the 16-bit control tests whether the drifting head carries accuracy. The radial oracle versus the 16-bit head separates radial inflation (the oracle recovers) from directional damage (only 16 bits recovers). This answers objection 1's cause point without entering WIN. (2) Whether drift is plan-dependent: D_{22,16} under P52DB7 versus P73HX1017. (3) Share of frozen writes in drifting heads versus stable ones. (4) Whether the count of unstable head-widths separates P69HG7 from P138C (an association only).
- arithmetic: Step 0 is about 3–4 GPU-h for 5 plans × 326K forced tokens. This is my estimate; the cost of the E-0155 p2 replay per plan is unverified. A C_w table, if missing, adds about 2 GPU-h. SDP iterations add 2–3 replays (about 2 GPU-h). Step 1 is 3 arms × about 1.5 GPU-h = 4.5, with the per-arm cost borrowed from E-0136 p3's arm set (split unverified). Step 2 on seeds 6–9 has 3 new arms (SDP, C′, H+S) at about 4.5 GPU-h; on seeds 10–13, 5 arms at about 7.5 GPU-h. The total is about 24 GPU-h, under the 64 GPU-h cap. Precision: paired SE about 2.2 at 120 × 4 seeds (E-0136 p3 and p69 7 MB contrasts) and about 1.6 pooled over 8 seeds. The lower bound clears 0 at observed differences of about 3.2 or more. Bytes: one 2↔3 swap moves 2 KiB plus scales inside 7.00 MB, and packed peak is measured per new arm.

```repair
repair:
- {id: "K2", answers: ["directional rounding damage could satisfy WIN; the matched-count control cannot separate proxy from cause -> matched-count control now ranks by C_w (live post-norm readout error, the directional measure), so a directional proxy ties and fails SDP − C' ≥ +4; cause moved to secondary through the 16-bit vs radial-norm oracle on the drifting head", "positive slope from a falling fp32 denominator -> defined as closed-loop drift on purpose (a quantized state that does not decay while the reference does is the same failure); whether it is harmful is decided by the contest, not assumed", "Eq. 8 does not give radial error zero price (‖G⊙S‖² ≠ 0) -> claim withdrawn; Eq. 8's gap restated as single-write pricing at the fp reference, blind to accumulated drift", "omitted P73HX1017 (55.8 %, head 22/16 at 2 bits, zero build cost) -> added as the deployment arm H, with the screened variant H+S; D2 ships H whenever the screen does not lift it by ≥3; its ineligibility as a method (G-89, post hoc) is priced apart from its deployment use", "head width does not follow accuracy across plans (pi_facts) -> screen made plan-conditioned (whole-plan closed-loop replay, iterated DP); step 0 KILL if the best plans are no more stable than the worst"], changed: "method: plan-conditioned iterated screen replaces the single-head teacher-forced replay; test: C_w-ranked matched-count control, plus the screen applied to the frozen best plan as a second contest (D2); new step-0 stop rules; radial-norm oracle as the cause diagnostic", dropped: ""}
```

```searches
searches: []
refs: []
papers: []
```

The repair needed no new external search: the new comparators (C_w, P73HX1017) are internal records. I could not verify:
- whether a per-head C_w table at 2–3 bits exists (step 0 checks it);
- the per-plan cost of the E-0155 p2 replay;
- the per-arm GPU-hours, which are borrowed from E-0136 p3.
