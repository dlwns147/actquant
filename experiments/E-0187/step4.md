# E-0187 step 4: the closing-mechanism test (why Q9 hits the cap more often than HX1017+quad)

**Status.** Built and CPU-tested on 2026-12-22. Nothing has run on a GPU yet. Every rule below is frozen before any output exists.

## Fact being explained (r32, stage 2 fresh, 634 pairs)

The setup: Q9 is deferred commit, with the PW queue repurposed as 8 pending tuples and a commit every 9 writes. It runs at the same bytes as HX1017+quad.

- **Accuracy:** pooled -1.7 pp [-4.1, +0.6], so INCONCLUSIVE.
- **Every Q9 loss is a Q9 cap hit** (MATH 8/8, Zebra 25/25).
- **Cap-discordant pairs:** 37 where only Q9 capped, 16 where only HX capped.
- **When both arms close,** Q9 is at least as accurate.
- **Capped outputs are not loops.**

**CPU facts added here** (from `results/pairs_s4.json`, built from `rows_*` plus the `out/s2` prompts):

- On the 37 Q9-only-cap items:
  - HX closed thinking (`</think>`) at position median 11,999 (p10 6,680, p90 14,297).
  - HX then answered in a median of 729 tokens.
- Q9's capped text contains no `</think>` at all in 31 of 37 items. The other 6 close late (15,245 to 16,291) and then run out inside the answer.
- The two arms' texts diverge at token median 35 (max 261). The pairing is therefore item-level, never trajectory-level.
- Mirror set (16 HX-only-cap items): HX never closed in 13 of 16, and Q9 closed at median 11,227.

## Question

Is Q9's failure to close a **local** effect of its state, or a **trajectory** effect?

- **Local:** given the same text, Q9 assigns a lower probability to `</think>` where the text closes. Forced-window KL would not see this.
- **Trajectory:** Q9's own reasoning path does not reach a closable point within 16,384 tokens.

If the effect is local: which heads carry it, and does the commit phase matter?

## Design

### Harness

**`code/br187s4.py`** is the stage-1 forced-scoring driver `br187` stripped of its per-head statistics.

- It runs the HX1017+quad engine eager: AWQ W4, KIVI K3, `ls126` per-row modes, and `stopq` through `br184b`/`br184q`.
- Every row is teacher-forced along one stage-2 text, from the first decode write to the text's end.
- **Per row and step,** in `.npz` arrays:
  - log p of the forced token, of `</think>` (id 248069) and of `<|im_end|>` (248046; this is also eos);
  - entropy;
  - KL(EX || row) against the EX row of the same text in the same batch;
  - the Q9 commit phase before the write;
  - the argmax token and its log p;
  - whether the row's own seeded stage-2 sampler would have picked the forced token. This is a fidelity check: the HX row on HX text replays the deployed sampler path.

**`code/hook187s4.py`** subclasses `hook187.Hook187` (`hook187.py` itself is untouched; md5 d981e882 on both ends).

- It adds the row-batched arm **QB**. QB is hook187's 'Q' arithmetic with the engine's stored-checkpoint convention (par187 `init='stored'`, validated by r11):
  - **Decode start:** mode 0 from decode write 1, with `stopq` giving the stored prompt-end state decoded at phase TT-1 and an empty queue. There is no boundary re-encode, and commit phases are TT0, TT0+1, ...
  - **Non-commit write:** `f32 += beta k (fp8(v) - v)^T`.
  - **Commit at writes 9, 18, ...:** `f32 := dec(Q(f32))` through hook187's `reenc` (the engine codec, `statecodecs.fit_codes` patched by d170) and `hook185.dec_O`.
- It uses the same functions and the same elementwise order as the stage-1 per-row Q path. It is batched only because the per-row stage-1 hook ran at 7.9 s per step on 48 rows.
- **Phase** (recorded before write n) = (n - anchor) % 9. It counts the exact pending writes, before the current one, on top of the checkpoint that this read sees. 0 means the first read after a commit; naturally it equals (n - 1) % 9.
  - Note: the read at a commit write still uses the pre-commit exact state, as in the engine. The commit's error first appears at the next read.

### Arms (all at the deployed HX1017 widths)

| arm | definition | what it tests |
|---|---|---|
| EX | `stopq@all` at write 1: exact fp32 recurrence from the stored prompt-end state | reference; teacher closing probability |
| HX | deployed HX1017+quad, no hook | incumbent |
| Q9 | QB, p = 9 | the arm that capped |
| Q9x2 | Q9, then after every write the 2-bit heads' state := EX's state of this step | H2: the closing deficit is carried by 2-bit heads. Q9 gives no error reduction there (stage-1 width ratio 0.94 at 2 b vs 0.13 at 8 b; G-V failed only at 2 b), and they are 421 of 768 heads |
| Q9xH | Q9, with the >2-bit heads := EX | complement of Q9x2; separates "2-bit specific" from "any error reduction helps" |
| Q9fc | Q9, plus a commit forced at write c - 1 (c = the text's close index), after which the 9-period restarts. The close read then sees a fresh checkpoint (phase 0) instead of the natural phase c-1 mod 9 | H3: closing loss depends on commit phase. A causal check of the phase split |

Smoke-only rows:

- **Q9s:** the stage-1 per-row Q path, `init='stored'`, with `klref` = the Q9 row. It is the batched-vs-per-row parity row.
- **Q9xA:** every head := EX. It must reproduce EX.

### Sets (`code/mkspecs187s4.py`; list `results/pairs_s4.json`; specs on the cluster tree `specs/s4*.json`, manifest `results/s4_manifest.json`)

| set | pairs | forced text | arms | role |
|---|---|---|---|---|
| P | 37 Q9-only-cap (36 with `</think>`; one HX text closes without it) | HX's (closed) | 6 | primary |
| B | 20 both-closed (5 MATH + 15 Zebra, rng 1874, both close points in [4000, 15600]) | **both** texts (Bh, Bq) | EX HX Q9 | sampling-selection control |
| M | 16 HX-only-cap | Q9's (closed) | EX HX Q9 | mirror |
| O | the 37 P items | Q9's own capped text | EX HX Q9 | missed closes on the failing trajectory |

**Why B exists (a confound of the requested primary).** At c, the generating arm *sampled* `</think>`. Its own probability there is therefore selected upward: it is a position where that arm's idiosyncratic deviation favoured closing.

- So D_close(P) = lpTE_Q9(c) - lpTE_HX(c) is biased negative even if Q9 has no local effect.
- On a both-closed pair:
  - forced on HX's text, D = true - s;
  - forced on Q9's text, D = true + s.
- Hence s_hat = (D(Bq) - D(Bh)) / 2 per pair, and D_close_corr(P) = D_close(P) + s_hat, with P and B resampled independently.
- The unselected comparator Q9 - EX at c is reported beside it.
- Before c, the generator sampled non-close tokens: a weak opposite selection, corrected the same way (u_hat).

### Jobs (tier a decisive, tier b secondary; groups are kept whole and packed by length, at most 114 rows)

| job | rows | steps (max text length) |
|---|---|---|
| s4a_00 | 114 | 16,053 |
| s4a_01 | 114 | 13,276 |
| s4a_02 | 114 | 9,132 |
| s4b_00 | 114 | 16,384 |
| s4b_01 | 45 | 14,906 |
| s4smoke_00 | 8 | 2,695 |

The smoke is 1 P pair, s2fz187245 (c = 2306), with the 6 arms plus Q9s and Q9xA.

## Hypotheses, frozen predictions, decision rules (`code/ana187s4.py`)

All CIs use the pair bootstrap: 10,000 resamples, `default_rng(0)` per interval. c is the close index, predicted at array index c - 1.

### Primary

As requested:

- **D_close(P)** = mean over the 36 P pairs of lpTE_Q9(c) - lpTE_HX(c), at HX's close point.
- **dKL(P)** = mean over all steps of KL(EX||Q9) minus mean of KL(EX||HX), on the same pairs.

**Verdict (frozen):**

| verdict | rule |
|---|---|
| **LOCAL** | CI_hi(D_close) < 0 and CI_hi(D_close_corr) < 0 |
| **SELECTION** | CI_hi(D_close) < 0 but CI_hi(D_close_corr) >= 0. The raw deficit is the generator's own selection; no local effect is shown |
| **NO_DEFICIT** | CI_hi(D_close) >= 0 |
| **KL_BLIND** | LOCAL and CI_hi(dKL) < 0: Q9 is closer to EX on average, yet less likely to close |

**Secondary** (a more powerful local test):

- **D_cand:** mean lpTE_Q9 - lpTE_HX over candidate positions, with the selection correction (D_cand_corr). Candidate positions are those before c with p_EX(`</think>`) >= 0.01, where the text did not close.
- Integrated hazard log-ratio before c.
- Closing-window KL (64 steps before c).
- D_end (`<|im_end|>`) and the answer-token log p.

### Phase

On P candidate positions:

- pair-clustered means of lpTE_Q9 - lpTE_HX by phase 0..8;
- the contrast phase 0 minus phases 1-8, for the closing log p and for KL;
- D_close by the phase at c, descriptive only: about 4 pairs per phase.

### Interventions

Delta_X = (arm X) - Q9 on P.

**Attribution** is judged on D_cand, because one close point per pair is too noisy for an arm difference: on synthetic data, Delta_x2 at c alone missed a +0.25 effect that D_cand recovered at +0.246 [0.213, 0.278].

| result | rule |
|---|---|
| **2BIT** | CI_lo(Delta_x2) > 0 and CI(Delta_xH) contains 0 |
| **WIDE** | the reverse |
| **BOTH** | both CI_lo > 0 |
| **NEITHER** | otherwise |

**PHASE_CAUSAL** is judged on D_close, since fc acts only from the close read on: CI(Delta_fc) excludes 0. The result is FC_HELPS or FC_HURTS; D_region (the close plus 8 answer tokens) is reported beside it.

### Tier-b readouts

- **Mirror:** D_close(M). Selection alone predicts > 0.
- **Own text (O):**
  - on Q9's capped texts: log hazard of Q9 vs EX and of HX vs EX;
  - the number of missed closes (positions with p_EX >= 0.1 and >= 0.01);
  - Q9 - EX and HX - EX at those positions;
  - the EX hazard on O texts vs on the P texts of the same items. A negative value means the Q9 text is less closable even for the exact model: the trajectory account.

### Frozen predictions (mine)

- **Verdict probabilities:** P(LOCAL) 0.40, P(SELECTION) 0.35, P(NO_DEFICIT) 0.25.
- s_hat in [+0.1, +0.5] nats.
- dKL(P) < 0 (CI_hi < 0) with probability 0.7, because stage 1 measured early windows only.
- **If LOCAL:** I expect 2BIT or BOTH (the 2-bit heads are where Q9 removes no error) and no PHASE_CAUSAL.
- **Own text:** EX's hazard on O texts is below that on P texts (CI_hi < 0) with probability 0.6. Part of the effect is trajectory, whatever the local verdict.

### What each outcome changes

- **LOCAL + KL_BLIND:** mean forced KL is the wrong selection measure for this decision. Next:
  - a closing-aware criterion (KL or log-hazard at candidate positions) for stage-1-type screens;
  - if 2BIT, an equal-byte Q9 variant that does not defer on 2-bit heads (or funds them), as a separate prereg;
  - if FC_HELPS, a close-triggered commit;
  - if FC_HURTS, commit staggering.
- **SELECTION or NO_DEFICIT:** the closing decision is not locally impaired. The caps are a trajectory effect, so the O set is the next readout:
  - if EX hazard on Q9 texts is low, Q9's early state error changes the reasoning path into non-terminating states. Look at where along the text the EX hazard of Q9 and HX texts separates (position-binned EX hazard; this needs no new GPU run);
  - if EX hazard on Q9 texts is high while Q9's own is low, it is local suppression concentrated where Q9's own text offered closes. That is a LOCAL signal the HX texts could not show.

## Gates (smoke, `code/smoke187s4.py`; all must pass before the tier-a jobs)

| gate | requirement |
|---|---|
| **G-B** | batched QB = per-row stage-1 Q: mean KL(Q9 \|\| Q9s) <= 1e-4, max \|d lp_forced\| <= 0.05 |
| **G-X** | Q9xA = EX: mean KL <= 1e-6, max <= 1e-4 |
| **G-P** | phase columns: Q9 = (n - 1) % 9, Q9fc = 0 at the close read |
| **G-C** | the forced token at c is `</think>`, and every row is complete |
| **driver assert** | PW queue storage empty at decode start for every row; this is the stored-checkpoint convention |

Information only: the HX row's sampler agreement over the first 256 steps and its first divergence, s per step, and peak GiB.

## Tests (CPU, login node)

- **`code/test_hook187s4.py`** (torch 2.14 CPU from the vllm venv site-packages; mocked codec and kernel; `tl_fp8` replaced by the torch e4m3 cast in both paths): **ALL PASS** (`results/test_hook187s4.log`).
  - T1: QB = per-row Q bitwise over 30 writes, including 3 commits.
  - T2: commit phase counters TT0 + 3.
  - T3: the restore 2 / hi / all rows equal EX on their heads (0.0), and differ elsewhere.
  - T4: forced-commit phases restart at 0 after fc.
  - T5: natural phases (n - 1) % 9.
  - The GPU-only parts are the Triton fp8 cast and the batched `fit_codes`; gate G-B covers them.
- **`code/test_ana187s4.py`** (synthetic outputs with known effects): **ALL PASS** (`results/test_ana187s4.log`).
  - Scenario "local": LOCAL, KL_BLIND, 2BIT, FC_HURTS; s_hat 0.31 (true 0.3); corrected -0.58 (true -0.54); phase-0 contrast -0.38 (true -0.4).
  - Scenario "selection only": SELECTION, corrected CI contains 0, mirror > 0.
  - Scenario "null": NO_DEFICIT.
  - A tier-a-only output directory is also accepted (M / O print n/a); probe files are ignored.
- **`code/smoke187s4.py`**: checked on a synthetic smoke file (PASS).

## Cost (estimate; the probe replaces it with measured numbers)

**Smoke:** 2,695 steps at 8 rows, about 0.3 GPU-h.

**Per-step time at 114 rows and 16-18k context, eager, with the QB hook:** not measured.

- Stage-1 eager rows without hook activity ran at 0.24 s per step (48 rows, 2k context).
- The QB hook adds batched elementwise work per layer, plus a `fit_codes` commit every 9 steps.
- My range is 0.5-0.8 s per step.

**Tier a:** 38,461 steps in total (16,053 + 13,276 + 9,132), about 5.5-8.5 GPU-h.

**Tier b:** 31,290 steps, with fewer QB rows per job, about 3.5-5 GPU-h.

**Total:** about 9-14 GPU-h. E-0187 has 12.6 GPU-h left (21.4 of 34 used). Tier a fits; tier b probably needs a budget raise.

**Probe** (`s4a_00`, 300 steps, all 114 rows; the KV and state are allocated for Tmax at admission, so peak memory shows at once): about 0.15 GPU-h. It gives s per step at full row count and confirms that 114 rows fit an L40S (48 GB). The jobs' GPU-h is then max_len x s/step plus a context-length growth term. If memory fails, rebuild the specs with `--rows 80`, which takes 7 s: `python3 code/mkspecs187s4.py /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187 /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187 --rows 80`, then re-sync.

## Launch commands (project root `rloop/`; coordinator only; gs14 L40S via container aqrl_e187)

```
# 0) copy step-4 code + specs to the gs14 asset tree and verify sha256 (no GPU)
bash experiments/E-0187/code/sync187s4.sh
# 1) smoke (1 pair, 8 rows, full 2,695 steps) + timing/memory probe (s4a_00, 300 steps, 114 rows) on one GPU, in sequence
python3 scripts/lab.py run E-0187 --gpus 1 --hours 0.6 --on gs14:<G> --note "step4 smoke (gates G-B/G-X/G-P/G-C) + s4a_00 300-step probe (s/step, memory at 114 rows)" -- bash -c 'bash experiments/E-0187/code/gs14w187s4.sh <G> s4smoke_00 && bash experiments/E-0187/code/gs14w187s4.sh <G> s4a_00 300'
python3 experiments/E-0187/code/smoke187s4.py /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187/out/s4/s4smoke_00.jsonl experiments/E-0187/results/s4_manifest.json
# 2) tier a (decisive), only after the smoke PASSES and the probe fits; one GPU each, in parallel
for j in s4a_00 s4a_01 s4a_02; do python3 scripts/lab.py run E-0187 --gpus 1 --hours 4 --on gs14:<G_$j> --note "step4 tier a $j (P + B forced closing test)" -- bash experiments/E-0187/code/gs14w187s4.sh <G_$j> $j; done
# 3) tier b (mirror + own text), coordinator's call on budget
for j in s4b_00 s4b_01; do python3 scripts/lab.py run E-0187 --gpus 1 --hours 4 --on gs14:<G_$j> --note "step4 tier b $j (M + O)" -- bash experiments/E-0187/code/gs14w187s4.sh <G_$j> $j; done
# Slurm L40S alternative for any job (cluster tree already holds code + specs; no sync needed):
#   PART=L40S python3 scripts/lab.py run E-0187 --gpus 1 --hours 4 --note "..." -- bash experiments/E-0187/code/sjobcmd187.sh s4_<job> 'bash code/run187s4.sh <job> 0'
# 4) analysis (login node, numpy; tier a alone is accepted)
python3 experiments/E-0187/code/ana187s4.py /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187/out/s4 experiments/E-0187/results/step4.json
```

Set `--hours` from the probe: max_len x s/step x 1.3.

## Doubts / open issues

- **EX is exact from the stored prompt-end state.** The one prompt-end encode is shared by all arms; EX is not a full-precision prefill. It is the same EX as stage 1.
- **Q9 here is the hook simulation, not the packed engine.**
  - The two match at the one-step level (r11 R-parity); free-running, both diverge like HX.
  - The HX row is eager with LS on, bitwise equal to the deployed path by the E-0184 D1 gate, but at a different batch composition.
  - The sampler-agreement column measures how far the HX row replays the deployed generation.
- **The requested primary has a built-in selection bias.** The correction rests on the B set and assumes s_HX ≈ s_Q9 and similar selection at B's close lengths (median 9.1k vs P's 12.0k).
- **Power is limited.** With one close point per pair, D_close has 36 points; D_cand is the better-powered local readout.
- **Restore arms copy EX's state after each write.** "2-bit heads exact" therefore also means "on the exact model's inputs". This is an intervention on the state, not on its codec alone.
- **Cost and memory at 114 rows and Tmax ~18k are unmeasured.** The probe exists for that. Tier b likely exceeds the remaining budget.
- **The B sample was drawn after r32.** The draw rule (task quota, close range, seed) is fixed in the code, and no step-4 output existed when it was drawn.
