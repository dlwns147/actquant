# Review 1221-1545 (Claude)

## Recommendation

**Open E-0185 now and put a width-specific cost test first, with an accuracy check of Wq03 beside it; do not gate either on more mechanism work.** The 2x2 anomaly factorial and the head-property test from the consult plan should run as side jobs.

Nothing has run since 12:32. `process/status.txt` (14:47) shows 0 of 12 shared GPUs in use and "할 일: 없음", and there is no `experiments/E-0185` folder. The two consults (1221-1235-mechcost, 1221-1300-crossfield) ended in "Review before GPU". The morning produced about one preregistered result every 20–40 minutes, then three hours of none, so the slowdown is a queueing choice.

## What the project knows now

All from `experiments/E-0184/results/`, on HX1017+quad unless noted.

| Finding | Numbers | File |
|---|---|---|
| No-stop is width-addressable in layers 10–14 | W+ rescue +33.3 pp [18.8, 47.9] capped; +12.0 [7.5, 17.0] on 200 fresh prompts; same bytes in 17–23: −2.1 and +0.5 | `d1/finding_d1.md`, `d1/finding_d1nb.md` |
| Donor damage is future-only | Past −8.3 [−22.9, 4.2]; Future +41.7 [20.8, 64.6] | `d1/finding_donor.md` correction |
| Donor layers differ | Layers 4–6 loss +20.8 [8.3, 33.3]; layers 0–3 loss +6.2 [−4.2, 18.8] | `d1/finding_donor.md` |
| A byte-neutral plan keeps about half of W+ | Wq03 at 6,997,856 B: +16.7 [0.0, 33.3] capped; +7.5 [2.5, 12.5] fresh | `d1/finding_wq03.md` |
| Format loss comes from answer-phase writes | B2T retention 27.1 % → 100 % when quantisation stops at the first answer token | `exp3/finding.md`, recomputed in `checks/c4/check.md` |
| All-layer exact rescues less than J alone on fresh prompts | Rall − RJ no-stop +5.5 [1.0, 10.5], survives the decode fix | `d1/finding_d1nb.md` |

## Where the chain is weakest

1. **Proxy to verdict is untested.** Every E-0184 outcome is a no-stop or parse rate. E-0183 already showed a plan can win one proxy and lose the verdict (B2T: MATH 83.5 vs 80.5, Zebra 24.7 vs 84.4; `log.md` 07:38). Wq03 is the first equal-byte plan that beats HX1017 on fresh-prompt no-stop, yet it puts 112 of 128 heads in layers 0–3 at 2 bit and its accuracy has never been scored. If it does not hold accuracy, the cost model is aiming at the wrong target.

2. **The localisation evidence does not price width.** The layer sweep measured restore-to-exact shares, which gave layers outside 10–14 almost nothing (10–14 together 0.89; `log.md` 09:15). Yet taking bits from layers 4–6 costs +20.8 pp. A usable cost is a curve cost(head, width) in the deployed context, and that has not been measured.

3. **Additivity is assumed, and the evidence leans against it.** Donor subset losses do not add (6.2 + 20.8 vs 33.3; 14.6 + 27.1 vs 33.3), W+ exceeds Rall, and Rall is below RJ. A dynamic programme over per-head costs is only legitimate if single steps predict packages.

4. **The capped panel is underpowered.** With n = 24 and K = 2, intervals are about ±15 pp, and the Wq03 rule failed on a lower bound of exactly 0.0. The 200-prompt batch-a set gave ±5 pp for the same arms and should be the primary panel.

## The test I would run first

Run a forced replay with the real per-write codec, switching widths from the branch point on. The donor result says the past costs nothing, so this is a clean paired measurement on one history.

- **Arms:** each of the 24 layers one menu step up and one step down (48 arms), plus the six existing packages (W+, Wc, Weq, Weq03, Weq46, Wq03) as wholes.
- **Histories:** non-benchmark only (batch-a), split into thinking and answer windows.
- **Score:** mean and upper-tail KL or JS against the HX1017 row.
- **Frozen pass rules, set before any output:**
  - Package scores reproduce the behavioural order: W+ better than Wq03, Wq03 better than HX1017, Wc about equal to HX1017, and Weq46 loss greater than Weq03 loss.
  - The sum of single-layer steps predicts each package score within a set tolerance.
- **Cost:** about 1–1.5 GPU-h by scaling from the 7-job, 0.55 GPU-h layer sweep; this is my estimate, not a timed run.

**One real risk:** mean forced KL may be too blunt. In the emulator smoke, the deployed row and the stop-quantising row differed by only 0.010 vs 0.008 mean KL (`log.md` 09:17) while no-stop differed by about 60 pp. That is why the tail statistic and the donor-rank clause are in the pass rule.

## Compared with the alternatives

- **Consult plan order (2x2 anomaly, then head-property test, then cost check).** The anomaly is +5.5 pp with a lower bound of 1.0 on one prompt set, and Exp 3 shows the opposite order. Explaining it does not yield a cost. It costs one extra arm (outside-J exact), so run it in parallel and do not wait on it.
- **Linearised propagated-error cost (C_A) first.** It is cheaper per head, but the PI's own objection stands: it is local on fixed tokens. The forced replay answers the same ranking questions without the linearisation and reuses br184q.
- **Outside the current lines.** I found no stronger direction in the records than a codec that protects the read direction (crossfield consult). Both consult authors left open whether it can be implemented at write time, so it stays second. I ran no literature search of my own, so I cite no external source.

## Uncertainties

- I did not open E-0185 planning files because none exist; the PI may hold a draft outside the records.
- `assigned.md` says "Your items: 1, 6 and 3". There is no `input.md` in this folder and I could not tell what the items refer to, so I give no input dispositions.
- The Wq03 accuracy cost is an estimate; I did not find a timed full 350-item run in the files I read.

```review
direction: {next: "Open E-0185 now on the idle GPUs: (a) forced replay with the real per-write codec, widths switched from the branch point, 24 layers x one menu step up/down plus the six existing packages (W+, Wc, Weq, Weq03, Weq46, Wq03), on batch-a non-benchmark histories, thinking and answer windows scored separately, mean and upper-tail KL/JS vs the HX1017 row; (b) in parallel, Wq03 vs HX1017+quad generated accuracy on the 200 MATH + 150 Zebra development items, same seeds, full cap, as a verdict only; run the 2x2 anomaly arm (outside-J exact) as a side job, not a gate", why: "The mechanism is established but two links to the goal are untested: no cost prices a width step in the deployed context (restore shares gave layers outside 10-14 almost nothing, yet donors in 4-6 lose +20.8 pp), and no E-0184 plan has been scored on accuracy (B2T won MATH and lost Zebra in E-0183). Nothing has run since 12:32 with 12 GPUs free.", evidence: "E-0184 results/d1/finding_d1.md (W+ +33.3 [18.8,47.9], Wc -2.1, Weq 0.0; corrected Rall +25.0); finding_d1nb.md (W+ +12.0 [7.5,17.0], Rall-RJ +5.5 [1.0,10.5]); finding_donor.md (Future +41.7 [20.8,64.6], Past -8.3; Weq46 +20.8, Weq03 +6.2; subsets not additive); finding_wq03.md (Wq03 +16.7 [0.0,33.3] capped, +7.5 [2.5,12.5] batch-a, 6,997,856 B); exp3/finding.md + checks/c4/check.md (B2T pB 27.1 -> 100 %); log.md 09:15 (layers 10-14 share 0.89), 09:17 (forced KL R0 0.010 vs R5 0.008), 07:38 (B2T MATH 83.5 vs 80.5, Zebra 24.7 vs 84.4); process/status.txt 14:47 (GPU 0 used, no task); consults 1221-1235-mechcost/compare.md (Review before GPU)", test: "Frozen before output: package replay scores must reproduce the behavioural order (W+ better than Wq03 better than HX1017, Wc about equal to HX1017, Weq46 loss greater than Weq03 loss) and the sum of single-layer steps must predict each package within a set tolerance", cost: "about 1-1.5 GPU-h for the replay table (scaled from the 0.55 GPU-h layer sweep; estimate), plus an estimated 2-4 GPU-h for the Wq03 accuracy check; under 2 h wall on the free Slurm pools", decide: "if order and additivity both pass then extend the table to per-head x width, DP at 6,997,856 B, freeze the forecast and score vs HX1017+quad; if order passes but additivity fails then allocate by layer blocks with interaction terms instead of a per-head DP; if the order fails then forced local measures cannot see the failure and the first-divergence token/error swap experiments become the main line; separately, if Wq03 accuracy is below HX1017 then add a finished-answer term before any DP, otherwise Wq03 is the first plan over the bar and the target for the cost model"}
blockers: []
```
