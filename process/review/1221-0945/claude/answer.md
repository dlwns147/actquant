# Review 1221-0945 (Claude Fable): E-0184 over the last six hours

## Recommendation

Continue E-0184, but move its next branch experiment onto the HX1017 + quad engine and swap "restore to FP32" for finite-width dose arms. Do this before spending more on the nearest-codec emulator decomposition.

E-0184 is the most informative work of the last three days. In about 2.5 hours it produced two large, paired, preregistered and recomputed causal effects:

- **Sustained state precision drives no-stop.** Rescue is -62.5 pp and harm +68.8 pp (log 08:46, after check c1).
- **The effect sits in the middle layers.** J = {11, 12, 14} gives rescue -37.5 pp [-54.2, -20.8] and harm +34.4 pp [+15.6, +53.1]. The control {19, 20, 22}, which has more 2-bit heads, gives 0.0 and +9.4 (`results/exp2/finding_conf.md`; check c2 "recomputed, consistent").

Compare the preceding days: C5q lost MATH by 26.5 pp, B2cT by 59.5 pp, and B2T kept only 25.8% Zebra solution retention (`E-0183/results/finding.md:18-23`). In E-0182 no cost beat published Eq. 8 on a panel where every swap was simply worse than HX1017 (`E-0182/results/finding.md:31,46`). The earlier root cause was ranking costs without knowing what the cost should measure; E-0184 fixes that.

## The weakest link now

The mechanism evidence does not yet connect to the deliverable. There are three gaps.

1. **Wrong plan and codec for the bar.** Exp 1, the localisation, the confirmation, the non-benchmark run (`prereg_nb.md:5`, "R0 (deployed DB7)") and the emulator all use DB7 with nearest rounding. The bar is HX1017 + quad at 77.8 / 85.9 (`goal_card.md:8`).
   - E-0182 step 1 shows the 2-bit error process differs in kind between the codecs: nearest lag-sum autocorrelation is +0.55 against quad -0.28, with 2.3x lower readout error under quad (`E-0182/results/finding.md:10-11`).
   - The emulator's own smoke shows nearest is "sticky" while independent per-step error random-walks (log 09:17).
   - So the emulator arms (emu_00..03: EN, EH, EQ, ED) decompose a mechanism the deployed quad codec may not share. The emulator also already misses the deployed forced KL by 3.0x on Q rows (`prereg_emu_v2.md:2`).

2. **Rescue-to-FP32 is not a width cost.** Layer shares measure the damage left at DB7's current widths. They do not give the marginal value of a byte.
   - Layers 0-6 show ~0 share while holding many 6-bit and 8-bit heads (`db7_widths.json`); layers 10-14 sit at 2.6-3.0 mean bits (`finding_loc.md:7`). That does not make early layers cheap to cut.
   - E-0182 warns that all five 100-pair exchanges around HX1017 made exit worse.
   - A cost C_h(b) needs the dose response at b = 2, 3, 4. Only the emulator's alpha dose approximates that, and it is not a deployable width.

3. **Headroom under the incumbent is unmeasured.** HX1017 + quad still caps 15.5% of MATH and 13.6% of Zebra (`E-0183/results/finding.md:15,22`). It misses the exit on 62% of fresh prompts (`E-0182/results/finding.md:24`). Whether state precision still causes those misses is unknown; the i1 design answer makes the same point (`ideas/i1/design/answer.md:5`). If an all-layer restore rescues little there, no state cost model can beat the bar on exit at 7 MB, and the effort should move.

## The cheapest decisive test

Use `br184q`, the quad-capable branch harness already built for Exp 3 (plain-vs-LS parity smokes qsmoke / qsmokeP were submitted at 09:38). Run the confirmed same-history, common-seed, full-cap design in an HX1017 + quad engine.

- **Histories:** about 24 capped and 16 finished HX1017 histories from E-0183 (31 MATH and about 74 Zebra caps exist), branched at p1, K = 2. Add the E-0182 batch-a prompts for the non-benchmark side.
- **Arms:**
  - R0: HX1017 as deployed.
  - Rall: stop quantising all layers (headroom and validity control).
  - RM5: stop quantising layers 10-14.
  - W+: every head in layers 10-14 raised one menu step from t_b (2→3, 3→4, 4→6).
  - Wc: the same added bytes placed in layers 17-23.
  - Weq: W+ funded at equal bytes by lowering 6-bit and 8-bit heads in layers 0-6.
- **Freeze beforehand:** thresholds relative to Rall, as in `prereg_nb.md:8`.
- **Cost:** about 1 GPU-h and under an hour of wall time. The 40-history, 5-arm confirmation took two jobs of about 950 s.

| Outcome | What it means | Next step |
|---|---|---|
| Rall rescue below about 10 pp, or CI includes 0 | State error is no longer the exit bottleneck under HX1017 + quad | Stop the exit line; keep Exp 3 (format) and put the remaining budget on accuracy among finished answers or on KV |
| Rall rescues, W+ gives ≥ 1/3 of it, Wc does not, Weq keeps a net gain | The layer-dependent dose response is a cost signal | Measure it per layer group and width on non-benchmark histories, DP it at 6,997,856 B, freeze the forecast, score against HX1017 + quad on 200 MATH + 150 Zebra (about 1 GPU-h). This is the first own-cost candidate with a causal basis |
| W+ rescues but Weq does not | Middle layers matter but HX1017's early-layer bits are not free | The cost needs a measured harm dose for the donor heads before any DP |
| Rall rescues but W+ does not | One menu step is too small or the effect is thresholded | Run a per-width ladder on J only |

## Against the alternatives

- **Current course as queued (emulator decomposition, then Exp 3).**
  - Exp 3 is well aimed and should run unchanged. It asks whether the format loss lives in ongoing state writes and in which layers, on the B2T quad engine. It replaces the block hybrids stopped at 07:1x (`E-0183/results/finding.md:6`), at lower cost and with paired power.
  - The nearest-codec emulator is the part I would deprioritise. Let the submitted jobs finish and score them against their prereg, but do not extend that line until the quad test says whether the mechanism survives the deployed codec.
- **Strongest alternative: a direct layer-shift plan scored on accuracy.** Give layers 10-14 more bits and run MATH and Zebra. B2T already did part of this: +168 KB and +204 KB in layers 10 and 12, with MATH caps 12.5 against 15.5 (unresolved). It also set layers 11 and 14 entirely to 2 bit and raised Zebra caps by 7.9 pp (`E-0183/results/finding.md:9,16,23`). That fits J but is confounded. A fresh accuracy run costs about 3x more per arm and is unpaired in history, and E-0182 says blind exchanges lose. The same-history dose test screens it first.
- **Outside literature.** I ran no search this round; the recommendation rests on the project's own records, and nothing in them points outside.

## Uncertainties

- All E-0184 effects are on selected benchmark histories, one site and the nearest codec. nb_00..04 were still running at my read.
- Check c1 left one-shot effects and the attractor question unresolved (log 08:46).
- "75% of rescue" is a ratio of effects, not an additive share (`check.md:26`).
- I could not confirm from files I read what an FP32-state arm scores under the current quad setup. `RESEARCH.md:29` records +29.9 pt for FP32 against 7 MB state in E-0142, which suggests only a few points of MATH headroom above HX1017 + quad. If so, Zebra and fresh-prompt exit are where a win can be resolved.
- `assigned.md` names items 1, 6 and 2 without saying of what. I read them as F1, F6 and F2 of review 1221-0345:
  - F1: the hybrids were stopped unrun; Exp 3 now carries that question.
  - F6: done; C5q lost on MATH.
  - F2: confirmed by outcome; the panel could not separate C2 from Eq. 8 (`E-0182/results/finding.md:46`).
- `RESEARCH.md` "Now" is dated 12-18 23:47 and still lists E-0182/E-0183 as running. It should name E-0184 and its two confirmed effects.

```review
direction: {next: "Run the confirmed E-0184 same-history branch design in the HX1017+quad engine (br184q) with finite-width dose arms: R0, Rall stopq, RM5 stopq, W+ (layers 10-14 one menu step up), Wc (same bytes in layers 17-23), Weq (W+ funded from 6/8-bit heads in layers 0-6); keep Exp 3 as frozen; let emu_00..03 finish but do not extend the nearest-codec emulator line first", why: "All causal evidence is DB7 + nearest + restore-to-fp32; the bar is HX1017+quad and the deliverable is a finite-width per-byte cost; quad's 2-bit error process differs from nearest, and headroom under the incumbent is unmeasured", evidence: "E-0184 log 08:46 (rescue -62.5, harm +68.8 pp); results/exp2/finding_conf.md (J rescue -37.5 [-54.2,-20.8], harm +34.4 [+15.6,+53.1], control 0.0/+9.4); checks/c2/check.md (recomputed, consistent); prereg_nb.md:5 (DB7 only); prereg_emu_v2.md:2 (EN 3.0x deployed KL); E-0182 finding.md:10-11 (nearest lag-sum +0.55 vs quad -0.28), :24 (HX1017 exit miss 62 %), :31 (all swaps worse); E-0183 finding.md:15-23 (HX1017 caps 15.5 % / 13.6 %; C5q -26.5, B2cT -59.5, B2T retention 25.8 %)", test: "About 24 capped + 16 finished HX1017 histories from E-0183 at p1, K=2, common seeds, full cap, six arms in one job, thresholds frozen relative to Rall; then the same on E-0182 batch-a prompts", cost: "about 1 GPU-h, under 1 h wall on Slurm RTXPro6000", decide: "if Rall rescue < ~10 pp or CI includes 0 then state error no longer limits exit under HX1017+quad: stop the exit line, keep Exp 3 and move to finished-answer accuracy or KV; if W+ >= 1/3 of Rall with Wc null and Weq net positive then measure the per-layer-group dose response on non-benchmark histories, DP at 6,997,856 B, freeze the forecast and score vs HX1017+quad on 200 MATH + 150 Zebra; if W+ rescues but Weq does not then measure donor-head harm doses before any DP; otherwise run a per-width ladder on J"}
blockers: []
```
