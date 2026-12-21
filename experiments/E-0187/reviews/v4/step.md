# E-0187 step 3: per-head width x commit-layout read-error table (offline shadow replay), law test, plan test, HXQ

Status: built and unit-tested on CPU; no GPU run started. All gates below are frozen here, before any recorder or replay output exists.

## Question

Stage 1 showed that Q9 (the PW queue bytes used as 8 pending writes, with a commit every 9 writes) halves forced-window KL at exactly 6,997,856 B. The per-width Q9/HX error ratio falls from 0.94 at 2 bits to 0.13 at 8 bits. That is a width x layout interaction.

Three questions follow:
1. Which law predicts how a head's read error responds to width under each commit layout?
   - 4^-b (the E-0185 assumption);
   - PACE (arXiv 2610.29545, Eq. 5);
   - the commit-error decomposition D_h(w, p);
   - a two-regime swamping law.
2. Does E-0185's frozen plan-level rejection still hold once the assumed 4^-b is replaced by the measured width response?
3. Under the winning law, what width plan (HXQ) does the incumbent allocator choose for Q9 at the HX1017 budget?

## What already exists, and what was missing

The per-head inputs are not recorded anywhere:
- Stage 1 `out/hx_*.jsonl.heads.npz` stores only per-head sums (rerr, ferr, nst, e2c, nc, e2init; [24, 32] per row).
- The E-0185 record files (`hook185.record_arrays`) store q, k, a and b, but no v and no boundary state.

A recorder was therefore written.

## Design

**1. Recorder: `code/rec187.py`.**
- It runs br187 unchanged and wraps `ls126.step_ls` after `hook187.install`, copying tensors only.
- For each recorded row, over the stage-1 window n in [t_b, t_b + 256] (257 writes, t_b = 1024), it stores:
  - q and k [T, 24, 16, 128] bf16;
  - v [T, 24, 32, 128] bf16;
  - g, beta;
  - the boundary: deployed O0 decoded at phase TT - 1 plus the PW queue and TT0 (R0 rows), or F0 = the fp32 slab (EX rows);
  - per-layer widths and codec weights L.w.
- Engine snapshots (O, Seff, F) at steps 0, 1, 2, 8, 64, 128 and 256 are taken for a frozen 96-head sample stratified by width x layer band (`results/heads187r.json`).

**2. History sets: `code/mkspecs187r.py`, already generated.**
- **val**: the 55 stage-1 scoring histories (T40 + S15), with EX + R0 rows copied from `specs/hx_*.json`. Specs: `rec_val_00..03`.
- **cal / ho**: 24 + 24 new histories from the E-0185 pools (`x2a` T-like, `x4h` S-like). They are disjoint from the 55, have length >= t_b + 257, and contain no `</think>` in the first 1,281 tokens. The first 32 T and 16 S in permutation order are alternated between cal and ho. Specs: `rec_cal_00/01`, `rec_ho_00/01`.
- Manifest: `specs/rec_manifest.json`, with sha256 per spec.

**3. Replay: `code/replay187.py`.**
- Batched GPU, fp32. The per-step loop issues a fixed set of batched kernels with no host linear algebra.
- Each head is carried alone (value columns do not mix), from the same recorded boundary, at widths {2, 3, 4, 6, 8}, in these layouts:
  - HX: deployed per-write re-encode + PW queue + quad on width 2;
  - Q1, Q3, Q5, Q9: boundary effective state encoded once (charged), commit every p writes, fp8 pending values;
  - Q3x, Q5x, Q9x: exact pending writes (diagnostic for the fp8 pending storage).
- The exact-intermediate reference runs from the deployed effective state on the same inputs.
- Codec: the engine's fit (`fitref168.fit_codes_ref` under E168_REFFIT=1) with the d170 quad dither (key(layer, head), phase = encode count).
- Outputs per head and cell: rerr, ferr, e2c, nc, sp2, e2init; per head: write energy, decay moments and nst.
- Parity on validation histories: the exact path is also run on the EX row's own inputs from F0, giving `rerr_par` (what stage 1 measured) and the snapshot relative errors.

**4. Validation gate: `code/val187.py`, zero free parameters.** At each head's own HX1017 width, pooled per stratum (T, S) over the 55 histories as in heads187 (D = sum rerr / sum nst), the table is compared with the stage-1 per-head R0 (for HX) and Q9 (for Q9):
- A1 = median over heads of |log10(D_table / D_measured)|;
- A2 = Spearman over heads;
- A3 = for each HX width class, |log10| of the median Q9/HX table ratio over the median measured ratio.

**5. Law comparison: `code/laws187.py`.**
- Laws are fitted on CAL only and scored on HO.
- Shared information set: the read error at the own width in each layout, encode energies eps at every cell, decay, and write energy. No law sees CAL read errors at w != w0.
- Laws (formulas in the docstring):
  - POW4: own-width anchor x 4^(w0 - w);
  - PACE: Eq. 5 as e(w) / (1 - a^(2p)), anchored at (w0, Q1);
  - DECO: G_h eps_commit(w, p) / p plus the width-free fp8 pending term;
  - SWMP: 1/p + (1 - 1/p)/(1 + rho^2), with rho^2 = write energy / (K V spacing^2).
- References: SEP (no interaction) and EMP (the full CAL table, as a ceiling).
- Score, in the allocator's currency J_h(w) = omega_h D[h, Q9, w], with omega_h = c69_h(w0) / D_CAL[h, HX, w0]:
  - Exchanges are byte-balanced, starting from HX1017: h moves up one menu step and g moves down one step with equal bytes (2<->3: 1,280 B; 3<->4: 2,048 B; 4<->6 and 6<->8: 4,096 B).
  - PRIMARY = the |dJ_true|-weighted share of correct predicted signs on the CONTESTED exchanges, i.e. those with |dJ_true| <= the median over all exchanges. This set is taken from HO truth and is the same for every law.
  - The all-pairs share is also reported. All-pairs does not discriminate: on synthetic data POW4 scored 0.985 vs 1.000 even with a 0.7-sigma per-(head, width) departure from 4^-w, while on the contested set it scored 0.853 vs 0.999.
  - An HO history bootstrap (200 resamples) gives each law's best share.
- Secondary outputs: the same scores under HX, Q3 and Q5; the within-head interaction (median over heads of (Q9/HX at 8 b) / (Q9/HX at 2 b) on HO); and the forecast log error.

**6. Plan-level rejection rerun: `code/plan187.py`.**
- Copies E-0185 decomp185 part (3) unchanged, except for the width response:
  - `4pow` reproduces E-0185 r40 (a check);
  - `meas_eps` uses the measured eps[HX] ratio;
  - `meas_read` uses the measured D[HX] ratio.
- Inputs are the E-0185 Exp 0 probe files and the E-0184 plans (Wp, Wc, Weq, Weq03, Weq46, Wq03).
- Menu widths outside {2, 3, 4, 6, 8} fall back to 4pow, and the count is reported.

**7. HXQ allocator: `code/alloc187.py`.**
- It uses the incumbent greedy (byte-identical to bytes187 / E-0128 p73) from HX1017, with all 768 heads free (no layer list), at 6,997,856 B.
- Cost = omega_h F_winner[h, Q9, w], clipped and isotonic. Variant `--price p69ratio`: c69 F[Q9]/F[HX].
- Q9 needs no extra bytes, so the width budget is unchanged.
- It writes `plans/HXQ.pt`.

**Incumbent allocator's per-head weights (the review question).** HX1017 comes from E-0128 `code/p73/mkp73hyb.py`:
- Start from H7 (a DP on the p69 costs).
- Swap in HG7 widths for layers 10-17 (p69 rescaled per 8-head group to the p65 group costs).
- Rebalance to equal bytes with a greedy on the p69 costs.

p69 = measured single-head output JSD vs the fp32-state reference: 64 windows, W4, fp32 compute, KV off, clipped and isotonic.

So the weights are measurement-derived (output JSD). They are not gradient-derived; DB7 was the gradient plan, and it lost. They are not accuracy-derived per head either. The layer 10-17 structure, however, was chosen after accuracy runs (p73: HX1017 55.8 vs H7 37.9 vs HX0 32.5). Not checked: whether the codec weights L.w are gradient-derived.

## Frozen gates and decisions

**G-V (validation).** PASS iff, in BOTH strata, all three hold:
- A1 <= 0.10 (a factor of 1.26);
- A2 >= 0.90, for HX and for Q9;
- A3 <= log10(1.25) at every width.

Diagnostics, which do not gate:
- parity A1 on rerr_par, expected << 0.10;
- the determinism of the recorder's own R0 stats vs stage 1;
- boundary init_rel;
- snapshot medians.

How to read the outcome:
- Parity passes and G-V fails: the gap is cross-layer input drift, i.e. cross-head interaction. The table is not used for allocation, and modelling cross-head interaction comes first.
- Parity fails: replay arithmetic is wrong. Fix it and rerun before reading anything else.

**G-L (law).** Run only after G-V passes.
- The winner is the highest PRIMARY among POW4, PACE, DECO and SWMP.
- A margin < 0.01 is reported as a tie, and the tied laws all go to alloc.
- A law counts as usable only if its PRIMARY is >= 0.90 and its bootstrap best share is >= 0.5.
- If EMP itself is < 0.90, the per-head table does not carry exchange signs across histories, and no law is adopted.

**G-P (plan test).**
- The E-0185 PASS rule is applied per mode.
- 4pow must reproduce r40 (no price passes). If it does not, the copy is wrong.
- meas_* is the answer to E-0185 check c1 ("holds under the assumed width scaling only").

**HXQ.**
- Produced only if G-V passes and G-L names a usable law.
- Its accuracy is NOT claimed from this step. It needs a forced panel (HXQ vs Q9-on-HX1017 vs HX on T40 + S15 via br187 with an HXQ plan) and then free generation, each preregistered separately.

## Cost (measured where stated)

**Recorder.**
- 8 Slurm L40S jobs (the stage-1 GPU type): 4 val jobs (32/32/32/14 rows, EX + R0 recorded) and 4 cal/ho jobs (32/16/32/16 rows, R0 recorded).
- Stage-1 48-row jobs took about 40 min, so this is about 15-40 min per job, about 2-4 GPU-h in total. This is an estimate, not a measurement.
- Disk: about 430 MB per validation history and about 240 MB per cal/ho history, about 35 GB in total, on `/data-store1` (gs14 `/SSD` has 70 GB free, too little).

**Replay.**
- Measured on CPU (`prof_replay187.py`: full-shape synthetic record, HX1017 widths, 96-head chunk = 3,840 states, 16 threads, statecodecs): 0.167 s per step per chunk, about 343 s per history for all 768 heads, about 9.8 CPU-h for the 103 histories.
- GPU: not yet profiled. The projection is about 10 ms per step per chunk, about 20 s per history, under 1 GPU-h total. The first GPU action is the profile below. If it is above 0.1 s per step per chunk on L40S, rerun with `--chunk 192`.

**Analysis.** val187, laws187, plan187 and alloc187 are CPU-only, minutes each.

Total: about 3-5 GPU-h.

## Tests (CPU, no GPU run)

- `code/test_replay187.py` (`results/test_replay187_cpu.log`): ALL PASS.
  - T1: identity codec and identity fp8, so every layout equals the exact recursion; max relative error 3.3e-14.
  - T2: an independent per-head reference loop written from the hook187 formulas. 0.9969 of 960 entries are within 1e-4 and the max relative error is 2.1e-3, against a frozen tolerance of >= 0.99 within 1e-4 and all within 1e-2 (fp32 summation-order codec flips).
  - T3: commit counts and the e2init charge.
  - The GPU path (fitref168 fit, Triton fp8) is not covered yet. Run `TEST_DEV=cuda` first.
- `code/test_ana187.py` (`results/test_ana187.log`, run in gs14 `aqrl_e187` with CUDA hidden): ALL PASS.
  - val187 passes on an identical table and fails when measured Q9 is x2 on 8-bit heads (A3).
  - The generating law (SWMP) wins or ties within 0.01. DECO ties at 0.999, because DECO uses the same measured eps.
  - EMP >= 0.95, and POW4 is below SWMP by > 0.02.
  - alloc187 lands at exactly 6,997,856 B.
  - plan187, rec187 and mkspecs187r compile.

## Launch commands (project root `rloop/`; container cwd `/SSD/actquant_rloop/E-0187`)

```
# 0) GPU checks first (replay arithmetic on the GPU codec; profile)
python3 scripts/lab.py run E-0187 --gpus 1 --hours 0.3 --note "step3 replay GPU test + profile" -- bash experiments/E-0187/code/sjobcmd187.sh rp_test 'TEST_DEV=cuda python code/test_replay187.py && python code/prof_replay187.py --dev cuda'
# 1) recorder (8 jobs)
for t in rec_val_00 rec_val_01 rec_val_02 rec_val_03; do python3 scripts/lab.py run E-0187 --gpus 1 --hours 0.7 --note "step3 recorder $t" -- bash experiments/E-0187/code/sjobcmd187.sh $t "bash code/runrec187.sh $t R0,EX"; done
for t in rec_cal_00 rec_cal_01 rec_ho_00 rec_ho_01; do python3 scripts/lab.py run E-0187 --gpus 1 --hours 0.7 --note "step3 recorder $t" -- bash experiments/E-0187/code/sjobcmd187.sh $t "bash code/runrec187.sh $t R0"; done
# 2) replay (after all 8 recorder jobs)
python3 scripts/lab.py run E-0187 --gpus 1 --hours 1 --note "step3 replay val (parity)" -- bash experiments/E-0187/code/sjobcmd187.sh rp_val 'mkdir -p out/replay && python -u code/replay187.py --jobs specs/replay_val.txt --heads all > logs/rp_val.log 2>&1'
python3 scripts/lab.py run E-0187 --gpus 1 --hours 1 --note "step3 replay cal+ho" -- bash experiments/E-0187/code/sjobcmd187.sh rp_calho 'mkdir -p out/replay && python -u code/replay187.py --jobs specs/replay_calho.txt --heads all > logs/rp_calho.log 2>&1'
# 3) analysis (CPU, container, CUDA hidden)
CUDA_VISIBLE_DEVICES= python code/val187.py out/replay out out/rec results/val187.json
CUDA_VISIBLE_DEVICES= python code/laws187.py out/replay specs/rec_manifest.json code/costs69.npz results/laws187.json --forecast-dir out/fc
CUDA_VISIBLE_DEVICES= python code/plan187.py results/plan187.json out/replay specs/rec_manifest.json /SSD/actquant_rloop/E-0185/out/e0ph_*.jsonl.probe.npz
CUDA_VISIBLE_DEVICES= python code/alloc187.py out/fc <WINNER> results/alloc187.json --plan-out /SSD/actquant_rloop/E-0187/plans/HXQ.pt
```

## Open issues

- The GPU codec path (fitref168, Triton fp8) is tested only by step 0 above. The CPU T2 used statecodecs.
- Snapshot parity covers 96 heads only. rerr_par covers all 768 heads.
- The table measures LOCAL error (exact and arm driven by the same R0 inputs). Stage 1 measured each row on its own inputs. The difference is cross-layer drift, which is what the parity diagnostic separates out.
- omega uses p69 costs (KV off, W4, fp32 compute). Some c69 entries may be 0 (reported as omega_zero_share). The p69 harness codec (PW and quad on or off) is not confirmed.
- Codec weights L.w: origin not checked.
- `costs69.npz` and `bits_HX1017.npy` are byte copies in `code/` (md5 659553e9..., 19d3b193...), because the gs14 `work/rloop` mount is stale.


## Ideas round i1 (blind authors' answers)

### decision
# Deferred commit: the period decision, taken by a read-averaged injection law

## 1. Evidence

**Published**
- **GGA+PW** ([arXiv:2610.39931](https://arxiv.org/html/2610.39931v1), §4.3, Eqs. 15–19; our extract `knowledge/literature/2610.39931.md:15`). The window holds m=8 FP8 (p, v) branches at 2,112 B per head. "The old state is updated and quantized at every step" (Eq. 19); only a write's entry is delayed. It gives no equation for error against the number of re-quantizations, and Eq. 8 has no period variable.
- **PACE** ([arXiv:2610.29545](https://arxiv.org/html/2610.29545), §3.1, Eq. 5, §5.2–5.3, App. A Table 3, Limitations). It rounds once every d_P tokens and buffers (a, k, v). d_P is one global value per configuration. Eq. 5 is E_h = e_h/(1 − a_h^{2·d_P}), assuming independent errors, and the top quarter of heads per layer by E_h get 8 bits. "We round to nearest throughout." Qwen3.5-4B INT4 averages 76.7 / 84.1 / 86.0 at d_P = 1 / 8 / 32. Period and width are not optimised jointly, and stochastic rounding under periodic rounding is untested.

**Ours**
- Repeated injection is the damage: correcting every write of a 256-write window gives +0.0183 nats/step over correcting one write (`E-0185/results/finding_exp1.md:31,140`).
- Removing all of the residual gives 0.0205 of the deployed 0.0211 (`finding_exp1.md:14`).
- No write-time price ranks the E-0184 equal-byte width exchanges (`finding_exp1.md:100–111`), under 4^Δb scaling only (`:141`).
- The incumbent's 6,998,272 B already contain 1,622,016 B of queue, 23 % (`E-0170/results/probes/p1.md` item 4), with one encode per decode step.
- The codec is 20.1 ms of the 43.4 ms step (same file, item 5).
- Dev headroom of the exact-state arm over HX1017+quad: +8.3 pp pooled (MATH +4.5 [−1.5, 10.5], Zebra +13.3 [8.0, 18.7]; `E-0185/results/dev_verdict.json`, `E-0187/plan.md:15`).

## 2. Gap

**Question.** By which law does a head's read damage fall with commit period p, and therefore how should bytes be split between period and width?

**Why it is open.**
- PACE prices the error at the commit instant, under nearest rounding, where independence is an assumption. It never trades p against bits.
- GGA+PW has no p.
- The E-0187 plan fixes p "from byte arithmetic" and funds it through the Eq. 8 DP (`plan.md:8–9`), so p sits outside the objective.
- Remedy B2 of 1220-0646 (not run) copied the PACE form.

**Gain.**
- Forced: at most 0.0205 nats/step, against a scorer CI half-width of about 0.003 (`finding_exp1.md:14`).
- Free generation: at most +8.3 pp pooled; the share reachable by p is unknown.

## 3. Hypothesis

**H (read-averaged injection law).** Under subtractive dither each commit injects error of energy e_h, independent of the update and of earlier injections. An injection contributes e_h·L_h summed over later reads, where L_h is its lifetime under the exact transitions replayed from the buffer. There are N/p commits per N reads, so the mean read error is D_h(p) = e_h·L_h/p = D_h(1)/p.

- This holds for every head, whatever its decay, and equally in every direction, so it also holds in the future-read subspace that carries 87 % of the KL (`finding_exp1.md:15`).
- Constant-a check: the commit-instant variance e/(1−a^{2p}), averaged over the p reads, is e/(p(1−a²)).

**Rival (PACE Eq. 5 used as the price).** The ratio is (1−a²)/(1−a^{2p}), so fast heads gain almost nothing. At a = 0.7, p = 8 the rival predicts 0.51 and H predicts 0.125.

**Second rival.** Injections are not independent, because the quad phases or clamp overload at 2 bits correlate them (derivation wlw1: the lag covariances decide). The slope is then not −1.

**Cheapest test** (forced replay, no byte matching, under 1 GPU-h).
- Use the 40 T + 15 S histories of E-0185 at HX1017 widths with quad dither.
- Commit every p ∈ {1, 2, 4, 8} with exact fp32 replay between commits.
- Record per head the mean of ‖(Ŝ_t − S_t)ᵀq_t‖² over the 256 writes.
- Fit log D against log p within terciles of the measured mean decay ā_h.

**Kills H.** Pooled slope shallower than −0.5, or the fast tercile following (1−a²)/(1−a^{2p}).

## 4. Idea: commit when the queue is full, and stop buying period by a price-free rule

**The decision taken wrongly.**
- The incumbent (HX1017+quad on PW-S8) commits 8 times per 8 tokens while holding 8 slots.
- The plan's D_p buys p−1 new bf16 slots (516 B each) by lowering widths through Eq. 8, with one p for all heads.

**Rule derived from H.** Minimise Σ_h c_h(b_h)/p_h under Σ_h [2048·b_h + s·(p_h − 1)] ≤ B.

- Doubling p halves a head's damage for s·p bytes.
- One more bit divides it by r_h(b) for 2,048 B, which is 2048/log2 r_h per halving (1,024 B at r = 4).
- Raise p_h while s·p_h < 2048/log2 r_h(b_h).
- The head weight c_h cancels. This matters because no cross-head price passes (`finding_exp1.md:100`).
- r_h(b) is the measured ratio of own read error from the same replay.

**Worked case: a 2-bit head of HX1017 (491 of 768 heads are width 2 in the DB7 plan; `p1.md` item 1).**

| step | bytes per halving of damage |
|---|---|
| bf16 slot, p 1→2 | 516 |
| bf16 slot, p 2→4 | 1,032 |
| bf16 slot, p 4→8 | 2,064 |
| width at r = 4 | 1,024 |
| the 8 slots the head already owns, used as the replay buffer | 0 |

- The plan chooses p = 4 on new bf16 slots. Its second doubling ties with width, so D_4 − WB is predicted to equal the gain of the first slot only.
- The rule chooses p = 8 on the existing 2,112 B queue. It holds raw (k, v, α, β) instead of propagated branches and commits once when full. No width is lowered. Predicted read-error ratio: 1/8.
- New bytes go to at most one further bf16 slot, and only where r_h < 4.

**Predicted score.**
- Forced KL reduction against HX1017+quad: (1 − 1/8) × 0.0205 ≈ 0.018 nats/step on T, from H and `finding_exp1.md:14`.
- Incumbent: 0 by definition.
- Free generation: unknown. The bound is +8.3 pp; measure after the forced stage.

**Cost.**
- Zero added bytes.
- Encodes fall 8×, against a codec share of 20.1 of 43.4 ms. Reads add up to 8 rank-1 terms per head.
- Net tok/s is unmeasured; report it next to the unchanged codec (G-97).
- Build: the commit trigger plus raw-slot replay, behind the plan's two gates (p = 1 bitwise equal, unquantised replay equal to the GDN reference).

**Retire if** any of these holds:
- H is killed.
- Forced D_8 − HX is below 0.004 nats/step in either stratum (the plan's gate).
- FP8 raw-slot replay fails the reference gate.

**Control if the cause is wrong.** Per-step commit with the dither phase advanced once per 8 steps (t → ⌊t/8⌋). This gives the same phase sequence with 8× more injections. If it gains as much, the effect is the phase, not the injection count.

**Nearest published.** PACE decides one global d_P and ranks heads for 8 bits by commit-instant E_h under nearest rounding. This rule prices period and width in one objective by the read-averaged 1/p law under dither, and stops by a weight-free within-head comparison.

**Repeats.**
- 1220-0646 B1 (whole-queue fold, not run). It was forecast below HX1017 as a replacement on DB7 with nearest rounding. Now it sits on HX1017+quad, where E-0185 measured repeated injection as the damage and dither makes injections independent.
- 1220-0646 B2. Its PACE-form objective is the rival here.
- "First-power" (dropped). That was a law in bits; this is a count of injections.

**Not proposed.** Per-head p_h ∝ √(c_h/s) across heads needs a cross-head price that the records do not have.

Sources: [arXiv:2610.39931](https://arxiv.org/html/2610.39931v1), [arXiv:2610.29545](https://arxiv.org/html/2610.29545)


### design
## Evidence

The common decision is **how many bits to give each head’s repeatedly rewritten historical matrix**. HX1017 changes that allocation, quad changes rounding, and PW protects recent writes while still requantizing history every step. Hold the widths and rounding law fixed. Change which historical state persists between reads. (`tried.md:34–36,42`; `E-0185/results/prereg.md:6,13`)

- Pan et al., [LeapQuant, Tables 2–3](https://arxiv.org/pdf/2609.38166#page=9), already establish periodic commit. On Qwen3.5-9B, INT8 per-window quantization raises AIME 2026 accuracy from 7.1% to 82.4% and LiveCodeBench v6 from 9.2% to 60.6%. Their window-length ablation includes four compensator tokens. Neither comparison prices the buffer against mixed low-bit widths under our cap.
- [GGA+PW, §4.3, Table 1 and Appendix B.4](https://arxiv.org/pdf/2610.39931#page=9) reports Qwen3.5-4B seven-task averages of 50.92% for GGA@4 and 69.83% with PW-S8, using BF16 weights. PW stores eight FP8 vector pairs, repeatedly transforming and rounding their key-side factors. History still undergoes stepwise quantization.
- Our W4/K3/PW-S8 HX1017+quad occupies 6,997,856 bytes. On 40 capped MATH histories, removing a read-visible 3.2% of residual energy throughout 256 writes accounts for 87% of the measured divergence effect. First-write-only removal gives −0.0006 [−0.0023,+0.0007]. At matched energy, random correction is harmful. Two-bit heads exhibit median codec amplification 6.6 at perturbation 0.01, versus 1.0–1.5 at higher widths. (`E-0185/results/finding_exp1.md:3,7–10,20,31,88–91,115–118`; `E-0185/results.jsonl:46`)

## Gap

**Can delaying the historical checkpoint while preserving a rolling interval of uncommitted writes beat both immediate writeback and disjoint-window replay at equal bytes?**

LeapQuant establishes the value of skipping commits. PW establishes the value of keeping recent writes separate. Their evidence leaves open whether the newest writes should enter the checkpoint at every block boundary. That distinction matters when even a small newly introduced residual can be amplified by the next encoding.

Measured recoverable headroom against FP32 state on 350 development items is **+8.3 accuracy points [4.0,12.6]**, comprising MATH +4.5 [−1.5,10.5] and ZebraLogic +13.3 [8.0,18.7]. The absolute ceiling from recovering all 44 FP32-only wins while retaining all HX-only wins is 12.6 pooled points. The paired development comparison has roughly ±4.3 points uncertainty. Deferred-commit gain and its own paired noise remain unknown. (`E-0185/results.jsonl:44`; `question.md:6–7`)

## Hypothesis

Repeated encoding introduces damaging innovations before recent writes have undergone subsequent delta-rule corrections. Keeping those writes outside the checkpoint through a boundary lets their corrections occur before rounding. The strongest rival is that only the number of encodings matters, in which case disjoint windows should perform equally well or better because they permit longer periods.

Test overlapping and disjoint replay at identical period, widths, buffer reservation and dither sequence. Independently compare the longest feasible disjoint period. Reject the overlap explanation if retaining the tail produces no improvement over same-period disjoint replay on fresh paired generation. Fixed-text error alone cannot decide this because every tested write-time price misranked the measured plan exchanges. (`E-0185/results.jsonl:41`; `tried.md:36,43`)

## Idea — retain two writes across each checkpoint

Use all 768 heads. Replace PW-S8 with three persistent BF16 tuples \((k,v,a,b)\) per head. Each costs \(2(128+128+2)=516\) bytes. Three require 1,548 bytes versus PW’s 2,048 FP8 payload bytes before scales. Reserve the existing queue allocation throughout the comparison. Verify actual layout and peak allocation. ([GGA+PW, §5 and Appendix B.4](https://arxiv.org/pdf/2610.39931#page=17); `E-0185/results/finding_exp1.md:10`)

For state orientation \(K\times V\), replay

\[
F_i(S)=a_iS+b_i k_i(v_i-a_iS^\top k_i)^\top .
\]

Maintain checkpoint \(C\) and chronological pending tuples. Append the current tuple in registers. Decode \(C\) and replay all pending transitions in FP32 for the current read. Whenever four tuples are present, encode the intermediate matrix after the oldest two transitions using HX1017 widths and quad indexed by commit count. Retain the newest two tuples unchanged. Compute the current read before introducing that checkpoint’s rounding error. Initialize with an empty queue at the common decode boundary.

**Concrete decision.** In E-0185’s 256-write MATH window beginning at 1024, immediate writeback makes 256 historical encodings. Starting empty, this design makes 127. At write four it commits through write two, preserving writes three and four. Ordinary period-two LeapQuant commits through four. This directly changes when the measured repeated perturbation enters recurrence. (`E-0185/results/finding_exp1.md:7,20,31`)

The width-cost model to test is the realized per-head read error under this checkpoint recurrence at each candidate width, against immediate-writeback error at the same width. Replay preserves cross-write terms. Require correct prospective exchange ordering before using it for allocation. (`tried.md:24,27`; `CHARTER.md:14–23`)

**Cost and controls.** Steady state averages 3.5 transitions and 0.5 encodings per token per head. Fuse replay by value tiles without global temporary matrices. Compare HX1017+quad, period-two disjoint, period-four disjoint, and immediate encoding spending reclaimed queue bytes on width. Measure packed peak bytes and tok/s alongside every arm. The throughput target is 6,000 tok/s, feasibility unknown. (`CHARTER.md:22–27,95–98`)

This revisits the unrun eight-write fold (`tried.md:51`) with a rolling checkpoint that survives boundaries. It also differs from the failed rank-restricted ring by preserving full-dimensional history (`tried.md:13,39`).

**Prediction and retirement.** Incumbent development accuracy is 80.5% MATH and 78.7% ZebraLogic. Candidate accuracy is unknown. Lock all arms before fresh paired 16,384-token generation and score correctness, caps and finished errors separately. Retire if the candidate cannot beat the strongest equal-byte control or fails hardware qualification. (`E-0185/results.jsonl:44`; `CHARTER.md:87–98,116–122`)

### outside
**Answer for E-0187: deferred commit inside the existing PW-S8 bytes (outside angle)**

The question's bf16 buffer should lose to width at equal bytes. The same idea with the buffer stored in FP8, in the bytes PW-S8 already reserves, should beat it. Nothing has been run; every number below is either measured in our records or derived from a cited model.

**Quantity every attempt chooses (closed to this angle):** the per-head state width. What is still open is when the state is re-encoded and in what precision the pending writes wait.

## 1. Evidence

- **What the incumbent does.** HX1017 + quad + PW-S8 is 6,997,856 B (`E-0185/results/finding_exp1.md:3`). In the published PW ([arXiv 2610.39931 §4.3, Eqs. 16–19](https://arxiv.org/html/2610.39931v1)), the old state is propagated, the oldest of m=8 FP8 branches is folded in, and the result is re-quantized: "The old state is updated and quantized at every step." Each branch costs d_k+d_v+8 = 264 B, which is about 1.03 bit/value at m=8 (B.5, Eq. 26, `knowledge/literature/2610.39931.md:15`).
- **Where the damage sits (E-0185).** Removing the residual of each quad re-encode, at every write of a 256-write window, takes back almost all of the KL to the exact state. Arm F gives dKL 0.0205 [0.0176, 0.0239] against an R0 level of 0.0211. Removing it once is not enough: X_W − X_1 = +0.0183 (`finding_exp1.md:14,31`, and correction 3 at :140).
- **Headroom.** The exact-state arm EE beats HX by +8.3 pp [4.0, 12.6] on 350 MATH+Zebra items (`E-0185/results/dev_verdict.json:84-91`). No state codec can gain more than this.
- **Decay of the heads.** 272 heads have a < 0.9, 189 have 0.9–0.99, 110 have 0.99–0.999 and 197 have a ≥ 0.999 (`E-0141/results/probes/p1.md:62-65`).
- **Outside source: mixed-precision summation.** [Hallman & Ipsen, arXiv 2203.15928](https://ar5iv.labs.arxiv.org/html/2203.15928):
  - Thm 5.2: the probabilistic error is bounded by √(2 ln(2/δ)) · √(Σ_k u_k² s_k²), where s_k is each rounded intermediate and u_k its precision.
  - Remark 5.4: "the aim should be to minimize the absolute values of the intermediate quantities [times their precision]."
  - The blocked/FABsum family ([Blanchard, Higham, Mary 2020](https://epubs.siam.org/doi/pdf/10.1137/19M1257780); I saw it only through search snippets, the PDF did not open) cuts the error constant roughly n/b times by rounding the large accumulator only once per block.

## 2. Gap

Every published state codec (PW, GGA, STEP, Weyl) rounds the largest quantity, the whole state S at precision u_state, once per token. In the Thm 5.2 sum that is N terms of u_state²‖S‖². The pending writes are small and are rounded only once.

The open question is whether the per-step re-rounding count, rather than the width, carries the HX→EE gap. If it does, a commit schedule recovers part of the +8.3 pp at zero extra bytes. E-0185 shows the damage comes from per-write residuals, but it never varied the number of re-encodes.

- Upper bound: +8.3 pp, from the EE arm.
- Cheapest scorer: E-0185's window dKL, with CI half-width about ±0.003 on 40 histories.

## 3. Hypothesis

**The derivation.** Under subtractive (quad) dither, each re-encode error is independent of the state, which is the independence assumption of the summation model. Commit every p steps, keep the writes in between exact, and average the read over the commit phase. The read error variance then becomes Δ²/(p(1−a²)) instead of Δ²/(1−a²): a factor of p, for any decay a.

**Cost per head (128×128 state, 16,384 values; p = 8).**

| Buffer | Bytes per step | Width it costs | Variance factor bought | Same bytes spent on width |
|---|---|---|---|---|
| bf16 k, v, a, b (the question's design) | 516 B | +2.0 b | 8× | 4^2 = 16× |
| FP8 log in the PW-S8 slot (proposed) | 264 B, already paid | +0 b | 8× | — |

So the question as posed predicts no. The FP8 log predicts about +1.5 bit-equivalent, since 4^1.5 = 8.

**Prediction.** At fixed HX1017 widths, KL(EX‖arm) in the T window falls about p-fold.

| p | dKL vs R0 (0.0211 × (1 − 1/p)) |
|---|---|
| 2 | ≈0.0105 |
| 4 | ≈0.016 |
| 8 | ≈0.018 |

**Rival explanation.** Static content error: damage comes from content rounded coarsely once and then read many times. Then the number of re-encodes does not matter and the gain is about 1×.

**Cheapest test.** Replay the 40 capped T histories with E-0185's readout (one GPU job on existing code paths). Arms: p ∈ {1, 2, 4, 8}, with the FP8 log at fixed widths.

**What kills the hypothesis.** If dKL(p=8) < 0.0105 (less than a 2× variance cut, against a predicted 8×), the hypothesis is dead.

## 4. Idea: deferred-commit log in the PW-S8 bytes (FABsum rule)

**Decision the incumbent gets wrong.** PW re-quantizes the old state at every step (p = 1) and stores propagated branches p_{j,t} = A_t p_{j,t−1}. Those branches are also re-rounded each step.

**Rule.**
- Store each write unpropagated: k_j in FP8, v_j in FP8, plus fp16 scales and fp16 a_j, β_j. That is 128+128+4+4 = 264 B, the same as a PW branch, because fp16 scales replace FP32 and free the 4 B needed for a_j and β_j.
- **Read:** propagate the query backwards, q̃ = A_{t0+1}ᵀ⋯A_tᵀ q, where A_j = a_j(I − β_j k_j k_jᵀ). Each step is O(2d), so up to 8 steps is a few hundred FLOPs per head. Then o = Ô_{t0}ᵀ q̃ + Σ_j v_j(stuff), with the branch terms built in the same backward pass.
- **Commit every m = 8 writes:** dequantize, apply the 8 rank-1 transitions and the 8 writes, then quad-encode once.
- Stagger the commit phase by head (head h commits when t ≡ h mod 8) so the load per step stays flat. This is standard load levelling from operations.

**Bytes.** Exactly 6,997,856 B, the same as the incumbent. No width moves, so the closed quantity is untouched.

**Run-time cost.** Re-encodes drop 8×. Rank-1 work per 8 tokens is about the same as PW. The read adds about 2·d·8 FLOPs per head. Report measured tok/s next to the unchanged codec, as G-97 requires.

**Concrete case.** Take a G2 head (layers 10–14, the largest share, `finding_exp1.md:35`) at 2 bits with a ≥ 0.999.
- PW-S8 commits at every write: 8 independent residuals of Δ²/12 each per 8 tokens, and each lives for about 1,000 steps.
- The proposal commits once per 8 tokens: 1 residual per 8 tokens.
- The log entries are rounded once, at a scale of one write, which is far smaller than ‖S‖ (Remark 5.4).

**Predicted score.**
- KL level: dKL ≈ 0.018 (from the derivation above), against 0 for the incumbent.
- Accuracy: unknown. Run the KL test first. The ceiling is +8.3 pp.

**What retires it.**
- The kill condition of §3, or
- no accuracy gain over HX1017+quad on the 350 dev items at equal bytes.

**Control.** Use the same unpropagated FP8 log with p = 1 (commit every step; same bytes and same format). If that arm gets the gain, the cause is that the branches are no longer re-rounded, not the fewer state re-encodes.

**Nearest published method.** [GGA+PW, 2610.39931 §4.3](https://arxiv.org/html/2610.39931v1) decides the same queue and bytes, but re-quantizes the state every step and propagates branches. This idea re-quantizes once per m writes and replays the transitions at read.

**Overlap with `tried.md:51`.** This is close to B1, "R1 whole-queue fold (re-encode once per 8 writes)". B1 was not run; it was set aside on a forecast of 60% MATH against HX1017's 66.24%. What is different now:
1. E-0185 has since measured that the per-write re-encode residual carries about 97% of the window KL (F = 0.0205 of 0.0211).
2. The buffer precision now follows a derived rule (the FP8 log in the PW slot, zero added bytes) instead of a bf16 buffer.
3. A KL-level kill test runs before any accuracy job.

**Sources:**
- [Hallman & Ipsen, arXiv 2203.15928](https://ar5iv.labs.arxiv.org/html/2203.15928)
- [Blanchard, Higham, Mary, SIAM J. Sci. Comput. 2020](https://epubs.siam.org/doi/pdf/10.1137/19M1257780) (search result only)
- [GGA+PW, arXiv 2610.39931](https://arxiv.org/html/2610.39931v1)

