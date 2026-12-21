# Research review 1221-0945 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-21 09:00.
Reviewers: codex, claude (lab mode: Codex astra and Claude Fable: Gemini sits out).

Choose in ONE decisions.jsonl row on the wake that shows it: {"review": "process/review/1221-0945", "chosen": "D1 | D2 | both | your own course", "why": "...", "test": "the next decisive test", "blockers": {"B1": "how it is resolved"}}: every B id resolved. Then tell the user each direction and what you do.

## D1 (direction)
- next: Run the confirmed E-0184 same-history branch design in the HX1017+quad engine (br184q) with finite-width dose arms: R0, Rall stopq, RM5 stopq, W+ (layers 10-14 one menu step up), Wc (same bytes in layers 17-23), Weq (W+ funded from 6/8-bit heads in layers 0-6); keep Exp 3 as frozen; let emu_00..03 finish but do not extend the nearest-codec emulator line first
- why: All causal evidence is DB7 + nearest + restore-to-fp32; the bar is HX1017+quad and the deliverable is a finite-width per-byte cost; quad's 2-bit error process differs from nearest, and headroom under the incumbent is unmeasured
- evidence: E-0184 log 08:46 (rescue -62.5, harm +68.8 pp); results/exp2/finding_conf.md (J rescue -37.5 [-54.2,-20.8], harm +34.4 [+15.6,+53.1], control 0.0/+9.4); checks/c2/check.md (recomputed, consistent); prereg_nb.md:5 (DB7 only); prereg_emu_v2.md:2 (EN 3.0x deployed KL); E-0182 finding.md:10-11 (nearest lag-sum +0.55 vs quad -0.28), :24 (HX1017 exit miss 62 %), :31 (all swaps worse); E-0183 finding.md:15-23 (HX1017 caps 15.5 % / 13.6 %; C5q -26.5, B2cT -59.5, B2T retention 25.8 %)
- test: About 24 capped + 16 finished HX1017 histories from E-0183 at p1, K=2, common seeds, full cap, six arms in one job, thresholds frozen relative to Rall; then the same on E-0182 batch-a prompts; cost: about 1 GPU-h, under 1 h wall on Slurm RTXPro6000
- decide: if Rall rescue < ~10 pp or CI includes 0 then state error no longer limits exit under HX1017+quad: stop the exit line, keep Exp 3 and move to finished-answer accuracy or KV; if W+ >= 1/3 of Rall with Wc null and Weq net positive then measure the per-layer-group dose response on non-benchmark histories, DP at 6,997,856 B, freeze the forecast and score vs HX1017+quad on 200 MATH + 150 Zebra; if W+ rescues but Weq does not then measure donor-head harm doses before any DP; otherwise run a per-width ladder on J

## D2 (direction)
- next: Finish E-0184 localization, then measure sustained finite-width benefits under quad on non-benchmark traces and test a retention-constrained reasoning cost at 6,997,856 bytes.
- why: Causal layer localization and the exact B2 sensitivity control provide a promising basis for a width model. Transfer from FP32 restoration to affordable width exchanges and preservation of requested output structure remain unresolved.
- evidence: E-0184/results/exp2/finding_conf.md conf_00/01: layers 11,12,14 rescue 37.5 pp and harm 34.4 pp. E-0183/results/finding.md: B2T 83.5 vs B2cT 21.0 MATH, finished Zebra retention 31.5 vs HX1017 97.7. E-0182/results/finding.md: only three post-exit key losses across six arms. E-0179/log.md:20 C2DP -17.0 pp MATH.
- test: First reproduce B2T-specific post-exit format loss on fresh non-benchmark nested-output prompts. Freeze actual quad 2-to-3 and compensating 3-to-2 exchanges from reasoning-only, retention-constrained and low-sensitivity control costs. Compare generated accuracy and retention on 200 MATH plus 150 Zebra development items, one seed, full cap, against matched HX1017 and B2T.; cost: Estimated 3–6 additional GPU-hours after ongoing localization, contingent on timed replay and cluster availability.
- decide: If retention recovers without a material reasoning loss and the predicted exchanges outperform the control, confirm on fresh items with two seeds. If the non-benchmark deficit is absent, repair the retention probe. If finite-width effects fail individually, revise sensitivity. If they work individually but fail jointly, test interaction-aware block allocation.


## The researcher's choice
{"id": "DEC-1221-b", "review": "process/review/1221-0945", "chosen": "D1, then D2's retention step", "why": "All causal evidence so far (E-0184: J={11,12,14} rescue -37.5, harm +34.4) is on DB7 + nearest codec + restore-to-fp32, while the bar is HX1017+quad and the deliverable is a finite-width per-byte cost. D1 asks the gating question for ~1 GPU-h: does state error still limit exit under the incumbent, and does a one-menu-step width dose in layers 10-14 (funded at equal bytes) carry it. D2's localization is already done (conf_00/01) and its 3-6 GPU-h retention-constrained DP only makes sense if D1's Rall rescue is real under quad; D2's first step (reproduce B2T post-exit format loss on fresh non-benchmark nested-output prompts) runs after D1 regardless, since retention is the second failure mode (E-0183 B2T Zebra retention 25.8 %).", "test": "br184q in the HX1017+quad engine: ~24 capped + 16 finished HX1017 histories from E-0183 at p1, K=2, common seeds, full cap, arms R0 / Rall-stopq / RM5-stopq / W+ (layers 10-14 one menu step up) / Wc (same bytes in layers 17-23) / Weq (W+ funded from 6/8-bit heads in layers 0-6), thresholds frozen relative to Rall before outputs; then the same on E-0182 batch-a prompts. Decide per D1: Rall rescue < ~10 pp or CI incl. 0 -> stop the exit line; W+ >= 1/3 Rall with Wc null and Weq net positive -> per-layer-group dose response, DP at 6,997,856 B, frozen forecast vs HX1017+quad on 200 MATH + 150 Zebra; W+ yes Weq no -> donor-harm doses first; else per-width ladder on J. Emu_00..03 finish, the nearest-codec emulator line is not extended.", "blockers": {}, "codex": "directions by reviewers codex+claude (process/review/1221-0945/findings.md)"}
# Review findings the PI did not take (for both plan authors and the referee; process/review/*/findings.md)

## 1220-0736 F2 (PI: kit rule (scripts/idea.py selector rotation), not project code: reported as a kit issue; no selector call ran with Gemini since)
- claim: The selector rotation permits Gemini to judge despite its proposal-only assignment.
- evidence: process/directives.md D-153; scripts/idea.py:39,300–315; PROCESS.md Idea cycle.
- consequence: A scheduled selection can violate the recorded role constraint.
- fix: Exclude Gemini from selector rotation while D-153 applies.

## 1220-0840 F5 (PI: SR-q/B2 t=0 one-sided rounding is one write of ~16k per row and decays with the state's forgetting (p2.md: mean |bias|/s 0.0144 over 2000 t); changing the codec would re-lock a queued experiment; its size is reported instead (amend173.json))
- claim: E-0173's SR-q and B2 arms start with a deterministic one-sided rounding at t=0 (SR-q always rounds up, B2 always rounds down) that their shared control quad does not have, so the S2 contrast is confounded
- evidence: E-0173/code/dithlib170.py:56-65 and patch173.py:17: P_t=t²φ+tψ gives u=0 at t=0, rule z=l+2 if u<r rounds up every element with r>0, mean bias +1 half-step; B2 with d=-1/2 maps y in [-1,1) to -1; quad decodes z+1, unbiased; E-0173/results/probes/p2.md:4 records u=0 at t=0
- consequence: SR-q or B2 can be retired at the t=63 replay gate or lose on accuracy because of a phase bug, and the C1/C2 attribution and the G-105 contest are decided on a defect
- fix: use P_{t+1} (or any per-element offset at t=0) for DM 3/4, add a t=0 bias check to selftest173, re-hash the lock before the queued jobs 1845391-4 start

