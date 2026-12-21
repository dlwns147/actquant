# E-0187 step 3: per-head width x commit-layout read-error table (offline shadow replay), law test, plan test, HXQ

**Status.**
- Built and unit-tested on CPU.
- Revised after the r12 GPU test failure (G-R below) and review v4 ('taken all'), before any recorder or replay output.
- Every gate below is frozen here. No table output exists yet.

## Question

Stage 1 showed that Q9 halves forced-window KL at exactly 6,997,856 B. Q9 is the PW queue bytes used as 8 pending writes, with a commit every 9.

The stage-1 per-width Q9/HX ratios (0.94 at 2 b down to 0.13 at 8 b) come from different head populations: 421 heads at 2 b against 18 at 8 b. They do not yet show a WITHIN-head width x layout interaction. The counterfactual replay measures it.

Questions:
1. Which width law transfers to held-out histories, judged by the allocation it induces?
   - 4^-b (the E-0185 assumption);
   - PACE (arXiv 2610.29545, Eq. 5);
   - the commit-error decomposition;
   - two-regime swamping;
   - the empirical table.
2. Does E-0185's frozen plan-level rejection survive the measured width response?
3. Which Q9 width plan (HXQ) does the exact-byte allocator choose?

## Inputs not already recorded

Stage 1 stores only per-head sums. The E-0185 records hold q, k, a and b, but no v and no boundary state. Hence the recorder.

## Design

**1. Recorder: `code/rec187.py`.**
- br187 runs unchanged; the recorder wraps `ls126.step_ls` after `hook187.install`.
- For each recorded row, over the stage-1 window (257 writes from t_b = 1024), it stores:
  - q and k [T, 24, 16, 128] bf16;
  - v [T, 24, 32, 128] bf16;
  - g, beta;
  - per-layer widths and L.w;
  - the boundary:
    - R0: O0 at phase TT - 1, the PW queue, TT0;
    - EX: F0 = the fp32 slab;
    - **Q9 (review v4 (4))**: F0 = the Q9 row's own stopq slab, taken before hook187's boundary encode, plus TT0.
- Engine snapshots at steps 0, 1, 2, 8, 64, 128 and 256 for the frozen 96-head sample `results/heads187r.json`.

**2. History sets: `code/mkspecs187r.py`, regenerated.**
- **val**: the 55 stage-1 histories (EX + R0).
  - **Q9 parity sample**: the stage-1 Q9 row for the first 2 and last 2 histories of each val job, 16 histories (10 T + 6 S). The manifest lists them under `q9par`.
  - Jobs `rec_val_00..03` have 36, 36, 36 and 18 rows.
- **cal / ho**: 24 + 24 new histories from the E-0185 pools. They are disjoint from the 55, with no `</think>` in the first 1,281 tokens. Jobs `rec_cal_00/01` and `rec_ho_00/01` record R0 only; their specs are unchanged (same sha256).
- Replay job lists:
  - `specs/replay_val.txt`: 55 lines, of which 16 have a 4th field (the Q9 record);
  - `specs/replay_calho.txt`: 48 lines.

**3. Replay: `code/replay187.py`.**
- Each head is carried alone, at widths {2, 3, 4, 6, 8}, in layouts HX, Q1, Q3, Q5, Q9, Q3x, Q5x and Q9x, against the exact path on the same inputs.
- The codec is the engine's: fitref168 on GPU under E168_REFFIT=1, plus the quad dither.
- Additions:
  - `--fp64` (r12; see G-R);
  - `rerr_late`: writes i >= 16 only, for transient sensitivity;
  - HX own-input parity `rerr_par` (and `rerr_par_late`);
  - **Q9 own-input parity `rerr_parQ9`**: Q9 at own width, from the Q9 row's own boundary on its own inputs, against the exact path on the EX inputs. This is what stage 1 measured for Q9. It also gives snapshot errors against the Q9 row's slab.

**4. Validation: `code/val187.py`.**
- Gate G-V, unchanged; see below.
- Added outputs:
  - **Q9 parity** per stratum on the 16-history sample. `parity_Q9` (A1, A2 vs stage-1 Q9 of the same histories) gives `parity_ok`. It also reports `local_Q9_vs_measured`, `drift_Q9_local_vs_own_input` and the recorder's own Q9 determinism.
  - **Transient**: per width, the median |log10(r_late / r_all)| of the width response r(w) = D[L, w] / D[L, w0], for HX and Q9. Off-width HX starts with one extra re-encode; own-width HX does not.

**5. Laws and allocation: `code/laws187.py`.**
- Laws are fitted on CAL only and scored on HO. The laws: POW4, PACE, DECO, SWMP, plus SEP (no interaction) and EMP (the CAL table).
- **PRIMARY (review v4 (3)): the allocation-level held-out test.**
  - Competitors: P69 (c69 itself, the incumbent's price, with no Q9 information), POW4, PACE, DECO, SWMP, SEP and EMP.
  - Each competitor gives ONE plan from CAL by the same exact-byte DP (`alloc187.dp`). Cost = omega_h F[h, Q9, w], clipped and isotonic, with omega_h = c69_h(w0) / D_CAL[h, HX, w0].
  - J_HO(b) = sum_h omega_h D_HO[h, Q9, b_h].
  - Reported per plan:
    - improvement over HX1017;
    - regret vs the HO-optimal plan b* (DP on the HO table);
    - share of the attainable improvement.
  - Paired HO-history bootstrap: 200 resamples, seed 1, with b* re-solved per resample.
- **Diagnostic**: the exchange-sign score on contested exchanges (|dJ_true| <= median), and the late-only rerun of the allocation test (`alloc_late`).

**6. Plan-level rerun: `code/plan187.py`.**
- E-0185 decomp185 part (3), unchanged except for the width response (`4pow` | `meas_eps` | `meas_read`).
- It reads only the replay table and the manifest, **never the laws187 output**. G-P is therefore independent of the law winner (review v4 (2)) and is reported whatever G-L finds.

**7. HXQ: `code/alloc187.py`.**
- The H7-style multiple-choice knapsack DP, exact in bytes. It runs in 256-B units: every hb(b), and BUDGET - FIX = 20,999 units, are multiples of 256.
- All 768 heads are free.
- It replaces the start-from-HX1017 greedy, which was a no-op at the exact budget (review v4 (1)).
- LAW = the G-L winner (any of the 7). It writes `plans/HXQ.pt`.

**Incumbent allocator.** HX1017 is built by E-0128 `p73/mkp73hyb.py`:
- H7 = DP on the p69 costs;
- HG7 widths for layers 10-17;
- an equal-byte greedy on p69.

p69 = measured single-head output JSD. It is neither gradient-derived nor accuracy-derived per head. The layer 10-17 structure was chosen after accuracy runs (p73: 55.8 vs 37.9).

**New fact (test_alloc187).** The exact DP on p69 alone at the HX1017 budget reproduces E-0128 H7: 3 of 768 heads differ, and it moves 140 heads relative to HX1017. H7 lost 18 pp of accuracy to HX1017. So the p69 currency (omega) prefers a plan that accuracy rejected. J_HO is a read-error objective priced in that currency, so an allocation-test win is not accuracy evidence. The forced panel stays necessary.

## Frozen gates and decisions

**G-R: replay arithmetic (r12).**

The GPU fp32 test failed marginally: 0.9885 of 960 entries within 1e-4, against a requirement of >= 0.99, and max relative 1.1e-2, against <= 1e-2.

Cause, measured on CPU (`results/test_replay187_cpu.log`, same test; the CPU fp32 run passes the old tolerance only by luck of fewer flips):
- 35 of 2,872 codec events show a level flip.
- Input divergence before each entry's first flip is <= 1.3e-7, which is fp32 summation-order scale.
- With the batched codec outputs forced into the reference, every entry agrees to <= 1.5e-6. Codec flips are therefore the only source above 1e-4.
- With fp64 state and pre-encode arithmetic (codec input still fp32), there are 0 flips and a max relative error of 1.2e-15.

Rule, frozen before the GPU rerun:
- T2e (flip attribution) must pass on GPU. If it fails, there is an arithmetic or formula error; fix it before anything else.
- Let ratio = fp64 / fp32 seconds per step from `prof_replay187`.
  - ratio < 2: the replay runs `--fp64`, and T2a (fp64, original tolerance: >= 0.99 within 1e-4, all <= 1e-2) must pass.
  - ratio >= 2: the replay runs fp32, and T2b must pass. Under T2b, an entry agrees if it is within 1e-4, or if it has >= 1 codec flip and agrees within 1e-4 once codec outputs are forced equal.
- The fp32 entrywise tolerance is NOT loosened.
- Why a flip-invariant criterion is valid: an isolated level flip from 1e-7 input noise is a legitimate alternative engine outcome, because the engine's own kernel order differs from both paths. Entrywise agreement then measures the chaos of the codec, not replay correctness. Forced agreement measures the latter.

**G-V: validation** (unchanged). PASS iff, in BOTH strata:
- A1 <= 0.10;
- A2 >= 0.90, for HX and for Q9;
- A3 <= log10(1.25) at every width.

Reading the result:
- HX parity and Q9 parity (`parity_ok`) both pass, but G-V fails: the gap is input drift, i.e. cross-head interaction. The table is not used for allocation, and modelling cross-head interaction comes first.
- `parity_ok` fails for Q9: a Q9-specific replay discrepancy. No cause is assigned and the table is not used.
- HX parity fails: replay arithmetic. Fix it and rerun.

**G-L: law / allocation.** Run only if G-V passes.
- Winner = the lowest J_HO among the 7 competitors.
- HXQ is built (LAW = winner) only if the winner's improvement-over-HX1017 CI lower bound is > 0.
- `separated` is reported (the winner-minus-runner-up CI excludes 0). If the winner is not separated, the report names the tie.
- If EMP wins, it is kept as the empirical baseline that analytic laws must beat.
- If P69 wins, the measured Q9 response adds nothing to allocation.

**G-P: plan test.** Reported regardless of G-L.
- E-0185's PASS rule is applied per mode. 4pow must reproduce r40 (no price passes).
- If meas_* restores the ordering, the scaling assumption is a credible cause of the E-0185 rejection.
- If every price still fails, downstream and cross-layer pricing goes before any further work on local error laws (review v4 (2); E-0185 r40: even the read-energy oracle preferred Wc over W+).

**HXQ accuracy** is not claimed here. It needs a forced panel (HXQ vs Q9 on HX1017 widths vs HX, T40 + S15) and then free generation, each preregistered separately.

## Cost

**Recorder.**
- 8 L40S jobs, about 15-40 min each, about 2-4 GPU-h (an estimate).
- About 37 GB on `/data-store1`; the 16 Q9 records add about 3 GB.

**Replay.**
- CPU measured earlier: 0.167 s per step per 96-head chunk.
- GPU: to be measured by step 0 for both modes. Projected under 1 GPU-h for fp32; fp64 at most 2x if selected.

**Analysis.** CPU, minutes. Each laws187 bootstrap resample re-solves one DP (about 1 s).

**Total:** about 3-6 GPU-h.

## Tests (CPU; logs in `results/`)

- **`test_replay187`**: ALL PASS.
  - T1 identity: 3.3e-14.
  - T2e: flips explain everything; forced agreement 1.5e-6; first-flip input divergence 1.3e-7.
  - T2b: 960 of 960.
  - T2a fp64: 1.0000, max relative 1.2e-15.
  - T3: commit counts.
  - The GPU path is covered by step 0 only.
- **`test_alloc187`**: ALL PASS.
  - The DP equals exhaustive search on 60 small instances (gap 0).
  - The review's swap (head 741 up 2->3, head 466 down 3->2) is profitable on p69 (+4.5e-6).
  - The DP at the exact budget reaches cost 1.687e-3, against 1.965e-3 for the swapped plan and 1.970e-3 for HX1017, with 0 slack.
- **`test_ana187`**: ALL PASS. It runs on synthetic SWMP-generated tables.
  - val187 passes or fails as designed.
  - Q9 parity is `parity_ok` on the sample.
  - The transient readout is 0 on a stationary synthetic.
  - The allocation test: SWMP captures 0.998 of the attainable improvement against 0.215 for POW4 and -0.241 for P69. EMP and DECO reach 0.998, and EMP wins narrowly.
  - All 7 plans stay within budget and the oracle's regret is >= 0.

## Launch commands (project root `rloop/`; container cwd `/SSD/actquant_rloop/E-0187`)

```
# 0) GPU replay test + both-mode profile (G-R decides --fp64 from results/prof_replay187.json)
PART=L40S python3 scripts/lab.py run E-0187 --gpus 1 --hours 0.5 --note "r12 rerun: replay GPU test (flip attribution, fp64) + fp32/fp64 profile" -- bash experiments/E-0187/code/sjobcmd187.sh rp_test2 'TEST_OUT=results/test_replay187_gpu.json TEST_DEV=cuda python -u code/test_replay187.py > logs/test_replay187_gpu.log 2>&1; r=$?; python -u code/prof_replay187.py --dev cuda --out results/prof_replay187.json > logs/prof_replay187.log 2>&1; exit $r'
# 1) recorder (8 jobs; val jobs record R0, EX and the Q9 parity rows)
for t in rec_val_00 rec_val_01 rec_val_02 rec_val_03; do PART=L40S python3 scripts/lab.py run E-0187 --gpus 1 --hours 0.7 --note "step3 recorder $t" -- bash experiments/E-0187/code/sjobcmd187.sh $t "bash code/runrec187.sh $t R0,EX,Q9"; done
for t in rec_cal_00 rec_cal_01 rec_ho_00 rec_ho_01; do PART=L40S python3 scripts/lab.py run E-0187 --gpus 1 --hours 0.7 --note "step3 recorder $t" -- bash experiments/E-0187/code/sjobcmd187.sh $t "bash code/runrec187.sh $t R0"; done
# 2) replay (after step 0 passes and all 8 recorder jobs end); ARITH from the frozen G-R rule
PART=L40S python3 scripts/lab.py run E-0187 --gpus 1 --hours 1.5 --note "step3 replay val (HX + Q9 parity)" -- bash experiments/E-0187/code/sjobcmd187.sh rp_val 'A=$(python -c "import json;print(\"--fp64\" if json.load(open(\"results/prof_replay187.json\"))[\"mode_selected\"]==\"fp64\" else \"\")"); mkdir -p out/replay && python -u code/replay187.py --jobs specs/replay_val.txt --heads all $A > logs/rp_val.log 2>&1'
PART=L40S python3 scripts/lab.py run E-0187 --gpus 1 --hours 1.5 --note "step3 replay cal+ho" -- bash experiments/E-0187/code/sjobcmd187.sh rp_calho 'A=$(python -c "import json;print(\"--fp64\" if json.load(open(\"results/prof_replay187.json\"))[\"mode_selected\"]==\"fp64\" else \"\")"); mkdir -p out/replay && python -u code/replay187.py --jobs specs/replay_calho.txt --heads all $A > logs/rp_calho.log 2>&1'
# 3) analysis (container, CUDA hidden)
CUDA_VISIBLE_DEVICES= python code/val187.py out/replay out out/rec results/val187.json
CUDA_VISIBLE_DEVICES= python code/plan187.py results/plan187.json out/replay specs/rec_manifest.json /SSD/actquant_rloop/E-0185/out/e0ph_*.jsonl.probe.npz
CUDA_VISIBLE_DEVICES= python code/laws187.py out/replay specs/rec_manifest.json code/costs69.npz results/laws187.json --forecast-dir out/fc
CUDA_VISIBLE_DEVICES= python code/alloc187.py out/fc <alloc.winner from laws187.json> results/alloc187.json --plan-out /SSD/actquant_rloop/E-0187/plans/HXQ.pt
```

## Open issues

- The omega / p69 currency: the DP on p69 reproduces H7, the plan that lost 18 pp to HX1017. The allocation test therefore ranks laws inside a currency that accuracy contradicts at the layer level. HXQ needs the forced panel before any claim.
- The table measures local error (arm and exact path on the same R0 inputs). Own-input parity exists for HX on all 55 histories and for Q9 on 16.
- Snapshot parity covers 96 heads.
- The p69 harness codec (PW / quad) is unconfirmed.
- The origin of L.w is unchecked.
- `costs69.npz`, `bits_HX1017.npy` and `bits_H7.npy` in `code/` are byte copies of E-0128 results (md5 659553e9, 19d3b193, b4bc43d0), because the gs14 rloop mount is stale.
