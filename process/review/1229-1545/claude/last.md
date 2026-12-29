# Research review 1229-0945 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-29 09:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1229-0945 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>" --blocker B1="<how it is resolved>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## B1 (blocker: the running step may be invalid)
- claim: Step 253's frozen ratio q = mean(B0, B1) / mean(A20, A40, A60, A80) compares truncated post-stretch windows for B0/B1 against full 512-token windows for A20..A80, biasing q downward toward false refutation.
- evidence: experiments/E-0194/code/read253.py:19 sums x[max(0,e-1):e-1+512, KL] without normalizing by remaining length; experiments/E-0194/gap248.txt:8 reports puzzle answer length quartiles [329, 560, 635, 757, 3826], so B1 (ending at n1+256) has <512 tokens remaining on ~75% of puzzles and B0 (ending at n1+128) on ~50%.
- fix: Before reading r3506 or launching parts 2-8, amend read253.py:19 to score per-token mean KL over remaining post-stretch tokens (or matched horizon min(512, len(x)-(e_B1-1)) per text) and print actual summed token counts per arm.

## D1 (direction)
- next: Fix read253.py's truncated 512-token sum before reading r3506, let running Steps 251/252/253-part1 finish, run two 0-GPU-h CPU checks (audit saved X .50 closed puzzles with tasks99.py and check online triggers phi_h / P_h on Step 252's carrier heads), then implement exact-token causal upward restoration and run end-to-end XE + exact-token rise at N16 .50 and on a single-template mixed-format panel.
- why: Steps 240b/242/243 closed monotone state pricing (KV is 71-95% of X's damage). Reversible, write-time-sensitive state precision (Steps 245-250, k74/k75 GO/GO) is the only open D1 contribution, but it currently relies on non-causal pre-</think> lookahead, loses to prompt-choice at 8K, and is confounded with proactive 2-bit forgetting; cap-triggered XE + causal exact-token rise at N16 .50 and on a prompt-blind panel directly settles whether it earns a method claim.
- evidence: read242.txt (r3430-r3433: 0-2.9% exposed heads reverse, 91-92% published scale feedback); read243.txt (r3442-r3449: N +6.1%, T +4.1% vs X); log.md 05:17 (age243: KV 71-95% of damage); read250.txt (r3496-r3499: unparsable 22.5% -> 1.8%, 88.0/83.0 vs X 66.5/58.2, vs prompt-choice 91.8/88.2); log.md 09:28 (r3488-r3489: XE N16 .50 closes 90.0% maths / 86.0% puzzles); p122.md (26/86 parser mismatches)
- test: 1) Fixed-window read253.py on r3506 (parts 2-8 only if q > 1.5); 2) 0-GPU-h CPU audit of saved X .50 puzzles + online trigger check (phi_h, P_h); 3) Full end-to-end causal XE + exact-token rise at N16 .50 (2 seeds) and single-template mixed-format panel vs X, PM-KVQ, and prompt-choice.; cost: 0 GPU-h CPU + 0-2 GPU-h Step 253 parts 2-8 (conditional) + ~3.9 GPU-h causal N16 .50 and mixed-format accuracy (conditional on Step 251 passing)
- decide: if Step 251 passes (>=83.8, puzzles >=82), fixed-window Step 253 confirms answer-onset sensitivity (q >= 3, lower CI > 1.5), and causal XE + exact-token rise clears N16 .50 and beats prompt-choice by >= +3 pp on the single-template panel then lock Reversible Cap-Triggered State+KV Allocation and move to Charter deliverables (packed peak VRAM, fresh eval, 9B); otherwise if the 0-GPU-h X audit shows >=10% unparsable closed puzzles in X at .50 test exact-token rise on X alone (~1.5 GPU-h), else stop bulk-cut+rise iteration and escalate to the user between locking X for Charter deliverables or lifting the pause on shared batch pooling.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Fix the window-truncation bug in [read253.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read253.py#L19) before reading `r3506`, let the running causal-mechanism triad finish (Steps 251, 252, and Step 253 part 1), and then test a *causal, cap-triggered, label-free* reversible state+KV rule (`XE` + exact-token rise) against `X`, `PM-KVQ`, and prompt-choice — while running a 0-GPU-h audit of `X`'s own saved `.50` puzzles to settle whether upward state restoration fixes a failure of `X` itself or only repairs proactive 2-bit cutting.**

#### Why this is the best way forward

In the last six hours, the project decisively closed the entire **static/closed-loop state-pricing** line (`Step 242`, `Step 240b`, `Step 243`, `age243.txt`) and uncovered something far more consequential: **asymmetric reversibility and write-time non-stationarity** between recurrent state and KV cache (`Steps 245–250`).

- **Why monotone state pricing is exhausted:** Step 243 ([read243.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read243.txt#L1-L49), `r3442–r3449`) proved that replay-fitted and horizon-weighted state prices perform *worse* than `X`'s gradient price on real progressive queues (`+6.1% [4.8, 7.6]` and `+4.1% [3.0, 5.2]` KL across 6 cells). `age243.txt` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5436)) showed why: KV grows with length and accounts for **71–95%** of `X`'s forecast damage, leaving at most 0.1–1.7% KL for better state pricing. Moreover, at `.60` and above no text in `X` hits the memory cap ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5438)).
- **What actually moves accuracy — and its two unresolved flaws:** Steps 245, 246, and 250 ([read245.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5464), [read246.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5476), [read250.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read250.txt#L1-L31)) showed that state precision is **reversible for future writes** (unlike KV) and **write-time sensitive**: 2-bit writes during thousands of thinking tokens leave puzzle answers intact, whereas 1–128 answer-opening tokens at 2 bit break JSON formatting (`22.5% → 1.8%` unparsable when no answer token is written at 2 bit; `XC` rises to **88.0% / 83.0%** vs `X` **66.5% / 58.2%** at N8 `.60`/`.50`). Prior checks `k74`–`k77` returned **GO/GO** on upward state re-solving inside a shared state+KV cap.
- **Why continuing unchanged is insufficient:**
  1. **Non-causal lookahead:** Both Step 250 (`r3496–r3499`) and running Step 251 ([mk251.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/mk251.py#L1-L12), `r3500–r3501`) rise at the 128-token boundary *before* `</think>` (up to 127 tokens of lookahead). The 128-token grid wait is an engine artifact, not a rule requirement; the engine must support **exact-token upward restoration** (delay = 0 answer tokens, causal).
  2. **The proactive cut / forgetting confound:** Step 247 ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5488)) showed a sharp jump between 3-bit (`57.7%` maths) and 2-bit (`88–91%` maths), where the 2-bit codec leaks **4.7%/write** vs 0.14%/write at 3 bit. Dumping 573 heads to 2 bit at token 0 (`XC`) is not derived from memory pressure, loses to the prompt-choice rival at 8K (`88.0/83.0` vs `91.8/88.2`, [read250.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read250.txt#L13-L30)), and collapses 16K puzzles (`XR` 79.8% vs prompt-choice 88.8%, `r3471–r3472`). **Cap-triggered cutting (`XE`, when memory first fills)** is the only version whose cut timing comes from the budget itself, and Step 249 (`r3488–r3489`) already recovered N16 `.50` puzzle closures from `77.5% → 86.0%` while keeping maths at `90.0%`.
  3. **Prompt-choice rival:** On separate maths vs. JSON prompt templates at 8K, a trivial prompt-kind selector already beats `XC`. To earn a method claim, a causal, label-free reversible rule must either **win at N16 `.50`** (where fixed 3-bit or early 2-bit fails one task) or **win where prompt-kind gives no signal** (e.g., maths-in-JSON / single-template mixed prompts).

#### Comparison with the strongest unmeasured alternatives

1. **Pure reversible restoration on `X` itself (no bulk 2-bit cut, no forgetting confound):** Nobody has checked whether normal `X` (which lowers heads to 2 bit only gradually under memory pressure) suffers answer-opening JSON/retention loss at `.50`.
   - *Cheapest observation (0 GPU-h, ~2 min CPU):* Audit saved `X` N8 `.50` and N16 `.50` closed puzzles using [tasks99.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0099/code/tasks99.py)'s actual grader (not `read245.py`'s stricter brace parser, per [p122.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p122.md#L3-L5)). If `X` itself loses ≥10% of closed puzzles to unparsable/corrupted answers at `.50`, upward restoration stands as a clean, confound-free fix to `X` without needing `XE`'s bulk drop. If `<2%`, then upward restoration only repairs damage created by bulk 2-bit cutting, and the method must be evaluated honestly as a cap-triggered bulk-cut + restoration rule.
2. **Label-free online rise trigger without `</think>`:** Instead of keying the rise to `</think>`, `c176` proposed online signals already computed in the forward pass — codec forgetting share $\phi_h(w,t) = \epsilon_w / (\epsilon_w + 1 - \rho_h(t))$ ([fable](file:///login2-data/leesangjun/SJ/actquant/rloop/process/consults/c176/fable/answer.md#L12-L18)) or innovation $\times$ lifetime $P_h(t)$ ([opus](file:///login2-data/leesangjun/SJ/actquant/rloop/process/consults/c176/opus/answer.md#L16-L24)).
   - *Cheapest observation (0 GPU-h, ~10 min CPU):* Compute $\phi_h(t)$ and $P_h(t)$ on the carrier heads identified by Step 252 across 40 recorded puzzle + maths traces. Only build an online trigger if one spikes cleanly (e.g., ≥3× above thinking median) within 16 tokens of answer onset; otherwise use exact `</think>` (a model-emitted boundary token, not a label) justified by Step 253's measured write-time sensitivity peak.
3. **Shared batch memory pooling (`Step 203b`):** Explicitly paused by the user (12-28 10:46, [goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L423)); not worth buying now, only an escalation path if Step 251 + the causal test fail.

#### Cheapest decisive test and decision rule

1. **Immediate (0 GPU-h + finish running `r3500–r3506`):**
   - Patch [read253.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read253.py#L19) to score **per-token mean KL** (or matched post-stretch window length) before reading `r3506`; launch Step 253 parts 2–8 (~2 GPU-h) only if `r3506` shows `q > 1.5`.
   - Run the 0-GPU-h CPU audit of saved `X` `.50` closed puzzles (using `tasks99.py`) and the 0-GPU-h online-trigger check ($\phi_h, P_h$) on Step 252's carrier heads.
2. **Causal end-to-end test (~3.5–4.5 GPU-h, conditional on Step 251 passing `≥ 83.8` / puzzles `≥ 82`):**
   - Implement **exact-token upward restoration** (rise at exact `</think>` or the winning CPU online trigger, 0 answer tokens at 2 bit, no lookahead) and run **full end-to-end generation from token 0** of `XE` + exact-token rise at **N16 `.50`** (2 seeds, ~2.4 GPU-h) and on a **single-template mixed-format panel** (maths + JSON puzzles behind one shared prompt wrapper, ~1.5 GPU-h) against `X`, `PM-KVQ`, and prompt-choice.
3. **Decide:**
   - **If Step 251 passes, Step 253 (fixed window) confirms the answer-onset sensitivity peak (`q ≥ 3`, lower CI `> 1.5`), and causal `XE` + exact-token rise clears N16 `.50` (`≥ 83.8`, puzzles `≥ 82`) and beats prompt-choice by `≥ +3 pp` where prompt-kind is uninformative:** lock *Cap-Triggered Reversible State+KV Allocation* as the D1 method and move directly to Charter deliverables (shared-slab measured peak VRAM, locked fresh evaluation, Qwen3.5-9B transfer).
   - **If Step 251 fails (`< 83.8` or puzzles `< 82`) OR Step 253 refutes write-time non-stationarity (`q ≤ 1.5` after window fix):** stop bulk-cut + rise iteration. If the 0-GPU-h `X` audit shows `X` itself suffers answer-opening JSON loss at `.50`, test exact-token rise on `X` alone (~1.5 GPU-h); otherwise escalate to the user with the clean negative evidence on single-text bit allocation and ask whether to lock `X` for Charter deliverables or lift the pause on shared batch pooling.

---

#### Progress

#### Last six hours (03:45 → 09:45) and what the last chosen direction established

The last review's chosen direction (`1229-0345`: D1 + D3, [decisions.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/decisions.jsonl#L276)) was executed rapidly and cleanly:

| Step / Runs | What it established toward the goal | What remains open / never tested |
|---|---|---|
| **Step 242** (`r3430–r3433`, [read242.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read242.txt)) | **Closed the 4-bit reversal as an allocator:** real on unrepeated writes in L0h16/17 (4/4 texts), but present in only 38/768 heads and **0–2.9%** of heads `X` keeps at 4 bit `≥1,024` tokens (below 5% bar). **91–92%** of the 4-bit state error (`18.8 → 1.6`, `16.9 → 1.4`) is **published scale-state feedback** (arXiv `2610.15139`). | None; cleanly closed. |
| **Step 240b & Step 243** (`r3434–r3449`, [read243.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read243.txt), `age243.txt`) | **Closed replay-fitted and horizon-weighted static pricing:** on real progressive queues (6 cells, 40 unseen texts), fitted `N` (`+6.1% [4.8, 7.6]`) and horizon `T` (`+4.1% [3.0, 5.2]`) both lose to `X`'s gradient price. KV is 71–95% of `X`'s forecast damage; age-aware pricing moves ≤1.7%. | None; `X` keeps its gradient price. |
| **Step 244 / 244b** (`haz244.txt`, `fork244.txt`, `fresh244.txt`) | **Closed given-text length proxies:** closing hazard (`Spearman .47 / -.49`) and unsure-token entropy drop (`.786` vs minus forward KL `.929` on 8 unseen sets; counterexample `Z` +464 tokens) cannot price length effects per unit. | Maths on unseen head sets (not worth 3 GPU-h without a unified currency). |
| **Steps 245–247** (`r3460–r3476`, `read245–247`) | **Established reversible state precision at 8K:** raising 162 heads `2 → 6 bit` at `</think>` paid inside the cap (`XR`) reaches **90.0%** at N8 `.60` and **87.5%** at `.50` (`+23.5 / +29.2` over `X`; `+12.8 to +17.5` over fixed 3/4 bit). **Failed at N16 `.50`:** `XR = 79.8%` vs prompt-choice `88.8%` (`-9.0 [-13.0, -5.2]`, 45/200 puzzles never close). | Causal exact-token rise; forgetting confound (4.7%/write at 2 bit). |
| **Steps 248–250** (`r3479–r3499`, [read248_b60.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read248_b60.txt), [read250.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read250.txt), [gap248.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/gap248.txt)) | **Isolated write-time irreversibility:** label-free `XC` (573 heads) failed at `.50` (76.0%) due to 22.5% unparsable JSON caused by waiting 1–128 answer tokens for the next block boundary (`0 / 14.7 / 31.9 / 45.2%` by quartile, `p<.001`). Rising before `</think>` cut unparsable to **1.8%** (`88.0% / 83.0%`), still below prompt-choice (`91.8% / 88.2%`). Delaying the cut to first-full memory (`XE`, Step 249) recovered N16 `.50` puzzle closures (`77.5% → 86.0%`). | Running: Step 251 (`XE` N16 `.50` answers), Step 252 (slow vs fast carrier), Step 253 (write-position KL). Still open: causal rise, Charter deliverables (packed peak VRAM, fresh items, 9B). |

#### Three-day arc and root cause of slowness

Over 12-26 → 12-29, the project progressed from hand-staged joint lowering (`JK`/`JKA`), to the unified queue `X` (`Step 179`), to testing and closing every fixed-length fidelity price (`Steps 227–243`), to discovering reversible write-sensitive state allocation (`Steps 245–250`).

The root cause of slowness over the three days — and the specific risk now — is **testing downstream accuracy fixes before verifying causal/structural constraints on the mechanism**:
- Days 1–2 spent ~50+ GPU-h iterating on static/closed-loop state prices before `age243.txt` (05:17 today) computed the 0-GPU-h upper bound showing KV already dominates 71–95% of `X`'s damage.
- Today's reversible-precision pivot moved much faster, but immediately built `Steps 248–251` on a 128-token block-boundary engine that injected 1–128 answer tokens of 2-bit noise (Step 248) and then forced a non-causal lookahead workaround (Steps 250–251), while postponing the 0-GPU-h check of whether `X` itself needs restoration or whether `XE` relies on 2-bit forgetting.

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

Across **74 completed runs (26.39 GPU-h)** since 03:45 ([jobs.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/jobs.jsonl)), GPU efficiency was high (and withdrawing `r3450–r3457` after `p118`/`age243.txt` saved 2.3 GPU-h). Four small process leaks share two root causes:

1. **Spec/engine/parser mismatches (`0.567 GPU-h` across 15 non-zero-rc runs, plus diagnostic skew):**
   - `r3428` (0.010 h, import path), `r3458` (0.006 h, non-128-multiple switch), `r3482–r3483` (0.015 h, `2 → 8 bit` re-entry disallowed by engine), `r3462` (0.535 h, post-run assertion bug in `verify245`; outputs still usable), `r3467–r3470` launched in the same command as `setcheck.py` after refusal ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5474)), `read245.py` wrong seed lookup (`p119`) and diagnostic JSON parser rejecting 26 answers that `tasks99.py` grades right ([p122.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p122.md#L3-L5)), and now [read253.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read253.py#L19)'s truncated `H=512` sum on `B0`/`B1`.
   - *Why & one fix:* Per-step scripts re-implement spec checks and JSON parsing instead of sharing one guard. Require `setcheck.py` (extended to all arm names and engine invariants: 128-grid or exact-token, max re-entry width ≤6) to exit 0 in a separate pre-launch gate, and import `tasks99.py`'s parser in every diagnostic script.
2. **Unchecked factual premises & storage hygiene (0 GPU-h wasted, ~15 min wall-clock delay):**
   - The premise "162 slow heads that X's price ends at 2 bit anyway" held only at N16 `.50` (161/162), not N8 `.60` (2/162) or N8 `.50` (90/162), invalidating `c175`'s four forecasts until caught by `end248.py` at 07:25 ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5491)). At 09:40, `/data-store1` hit 49 GB free, briefly blocking Step 252/253 launch ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5556)).
   - *Why & one fix:* Auto-print per-cell head counts in consult prompts that name a head subset, and archive graded `rows_*` intermediates automatically at the end of grading.
   - *(Note: `process/status.txt` at 08:46 showed 0/12 Slurm GPUs used while `gs14` carried all runs; not a fault for fast interactive diagnostics, but Slurm is ready once a causal rule locks for multi-cell / 9B confirmation.)*

---

#### Material Uncertainties

- **Step 251 (`r3500–r3501`), Step 252 (`r3502–r3505`), and Step 253 part 1 (`r3506`) are still running:** Their outcomes directly gate whether `XE` survives at N16 `.50`, which heads carry the answer-opening harm, and whether write-time KL peaks at answer onset.
- **Forgetting confound:** Even if `XE` + exact-token rise wins at N16 `.50`, it remains unmeasured how much of its maths gain comes from 2-bit's 4.7%/write decay (`2611.40077`) vs. freed KV budget, and whether `X` itself has any answer-opening JSON failures at `.50`.
- **Exact-token rise vs. Step 250's pre-`</think>` bound:** Step 250 protected up to 127 thinking tokens before `</think>` as well as token 0 of the answer ([p122.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p122.md#L7)); exact-`</think>` rising has not yet been measured directly (though quartile-1 delay `1–25` tokens already had `0.0%` unparsable in [gap248.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/gap248.txt#L6)).
- **Charter deliverables still open:** Equal measured packed peak VRAM (shared slab), locked fresh evaluation items, and Qwen3.5-9B transfer have not started.

## D2 (direction)
- next: Test whether the early 2-bit cut is forgetting through the codec: the 162 slow heads at X's own widths with the 2-bit code's loss of old content (4.7 % a write) in the write law from token 0, thinking half; first the no-GPU check that native half life against the code's 14 writes separates the arms on file. Steps 251, 252, 253 finish as sent.
- why: Every gain since step 224 is maths thinking that closes; the arms on file fit one account (slow heads + 4.7 % loss shorten; fast heads at 2 bit and slow heads at 3 bit do not); if true, XR against N is the unequal treatment the user ruled out on 12-28 08:19, the fair rival is M, and retention is a continuous knob that width is not, which is what N16 puzzles and the prompt-choice rival need.
- evidence: log 07:22 (risk named, untested), c175 (all five name forgetting), plan.md line 43 (2-bit code loses 4.7 % a write; Z's 315 fast heads), chk248 (Z does not shorten: N8 .50 34.1 vs X 39.6), step 247 r3467-r3476 (3 / 4 bit: 77.2 / 76.2 vs XR 90.0), step 248 r3484-r3485 (maths close XC 93.4, XW 96.7, X 49.5), RESEARCH.md (R with added forgetting 86.2 / 89.8 vs XR 87.5 / 90.0 at N8; M 83.8 vs XR 79.8 at N16 .50; M 79.0 at N8 .50), step 250 r3496-r3499 (unparsable 22.5 -> 1.8 %), step 246 N16 r3471-r3472 (45 of 200 puzzles never close)
- test: N8 .50, two seeds, thinking half: X's widths with the 162 heads' law at -4.7 % a write, share of maths texts that close against XW 96.7 and X 49.5; doses of about 1 % and 2 % beside it if cards are free; cost: no GPU for the half-life check; about 1.6 GPU-h for the arm, about 3 more for two doses
- decide: if maths close >= 85 % then the cause is retention: tell the user before further XR / XC rows, owe rivals with the same law (arm M), price retention by head and phase, and run the dose arm at N16 .50 puzzles; if <= 65 % then 2-bit noise itself shortens and the current course (steps 251 to 253, rise by a position price) goes on unchanged; between: read the dose curve

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1229-0945

#### Recommendation

**Before building a price by position (steps 252, 253), test whether the early 2-bit cut is added forgetting delivered through the codec.** Run the 162 slow heads at X's own widths with the 2-bit code's loss of old content (4.7 % a write) put into the write law, and read whether maths thinking closes as it does under XW. Let steps 251, 252 and 253 finish; none is invalid.

Every gain since step 224 (XW, XR, XC, step 250's 88.0 / 83.0) comes from maths texts closing early. The record already holds a one-parameter account of when that happens, and nobody has tested it:

| Arm on file | 2-bit code loss a write | Heads affected | Maths texts that close |
|---|---|---|---|
| X, N8 .50 | none early | – | 49.5 % |
| Z (315 fast heads at 2 bit from the start) | 4.7 % | fast heads only | no shortening (N8 .50 34.1 against X 39.6 right) |
| XF3 / XF4 (162 slow heads at 3 / 4 bit) | .14 % at 3 bit | slow heads | no maths gain (57.7 / 59.3 right at .60) |
| XW (162 slow heads at 2 bit) | 4.7 % | slow heads | 96.7 % |
| XC (573 heads, 161 of the slow ones) | 4.7 % | slow + fast | 93.4 % |

A loss with a half life of about 14 writes changes little in a head that already forgets within 32 tokens, and changes everything in a head that does not. That fits all five rows without a free parameter. It would also explain the "jump between 3 and 2 bit" (a 34-fold jump in loss rate, log 07:22). I think it would explain the other two findings of the window as well, though that is my reading and unmeasured:

- **Broken JSON (step 250).** The first answer tokens written at 2 bit are erased before the rise, so a later 6 bit cannot bring them back.
- **16K puzzles that never close (step 246 at N16).** The lead's own reading at 08:05 was "results of earlier steps are not kept".

The lead named this risk at 07:22 ("the gain may be forgetting under another name"), and all five models in c175 named forgetting as the likely reason. No arm separates the two. The closest fact on file is plan.md line 43: Z's 2-bit heads "still lose 4.7 % of old content a write (the 2-bit codec itself)".

**Why it matters now.** Three things turn on it.

1. **The comparison.** The user ruled on 12-28 08:19 that no arm carries added forgetting, and RESEARCH.md records that forgetting is worth about 30 points to PM-KVQ at N16 .50 (M 83.8 against N 52.5). If XW is forgetting, the XR rows against N are the unequal treatment that page already warns of.
   - R with added forgetting scored 86.2 / 89.8 at N8 .50 / .60 on 12-28; XR now scores 87.5 / 90.0. R used other widths (A2), so this is suggestive only.
   - The fair rival on file would then be M: 79.0 at N8 .50, and 83.8 at N16 .50 against XR 79.8.
2. **The method.** Width gives only two doses, .14 % and 4.7 %. Retention is continuous, set per head, and need not wait for a multiple of 128 if the law can change at any token (I did not check the engine). A middle dose might shorten maths without losing the 16K puzzles, which is the cell where the prompt-choice rival wins by 9.0.
3. **The user's own frame.** On 12-28 07:54 and 07:58 the user allowed forgetting if it is derived from the problem and not set by hand. "Below 3 bit the code itself forgets, so width and retention are one decision, priced by each head's own half life" is such a derivation. Plan.md line 42 proposed that idea and step 186 dropped it on a KL test, before anyone knew that the effect that pays is length.

**The test.**

- **No GPU first.** From the tables on file, compute each head's native half life against the code's 14 writes. Check that this one number separates the 162 from Z's 315 and orders XC's 573. Compare maths closing position of R (A2F + U8a) with XW on shared items.
- **Then one GPU arm, thinking half only.** N8 .50, two seeds, about 1.6 GPU-h. X's widths, with the 162 heads' law carrying −4.7 % a write from token 0; U8a already does this at 8 bit. Add two doses (about 1 % and 2 %) if cards are free, about 3 GPU-h more.
- **Not the converse arm.** Compensating the 2-bit loss collapsed texts in E-0191 step 17c.

**What each outcome changes.**

- **Maths close ≥ 85 %** (XW 96.7, X 49.5): the cause is retention.
  - Tell the user before any further XR / XC row; this is the "which setting next" answer owed.
  - Reframe step 253's price as a price of retention by position.
  - Run the dose arm at N16 .50 puzzles.
  - Owe arm M-style rivals with the same law.
- **Maths close ≤ 65 %**: 2-bit noise itself shortens. The reversible-width claim stands apart from forgetting, and the current course (252, 253, 251) is right as it is.
- **Between**: both contribute; the dose curve says how much.

**Against continuing unchanged.** Step 253 measures paired KL of a 2-bit stretch by position on given text. It can show that the answer's first tokens are dear. It cannot say why 2 bit shortens thinking: haz244, step 244b and c167 found that nothing taken on given text forecasts length. So the course would end with a price for the rise and still a hand rule for the cut.

**Strongest alternative nobody has measured.** A prompt-blind rule that matches the prompt-choice rival (2 bit for maths, 3 bit for puzzles; 91.8 / 88.2 at N8). The dose arm is its cheapest observation: if a middle loss rate closes maths and keeps puzzles, one setting serves both kinds.

#### Progress

**Six hours (03:57 to 09:45).** About 80 runs were started. Nearly every step had a frozen rule and a written forecast.

- **The last review's test finished in 35 minutes.** Step 242 (r3430 to r3433) showed the width reversal is real on non-repeated writes. It reaches 0 to 2.9 % of the heads X holds at 4 bit, and 92 % of it is the published scale feedback (2610.15139). It was stopped as an allocator by its own rule.
- **Prices fitted from replays are dead.** Step 240b (r3434 to r3441): +18 % at 6 MB, −16 % at the .50 end. Step 243 (r3442 to r3449): +6.1 % [4.8, 7.6] on real queues, and +4.1 % with tokens left. X keeps its gradient price.
- **The ceiling of "what to lower" was measured (05:29).** KV makes 71 to 95 % of X's forecast damage. At .50 every miss is a text that fills the memory; at .60 and above none is. Choice of units can win about 10 points at .50 and nothing above.
- **A new finding: a state width can be taken back.**
  - Step 245: raising the 162 heads 2 → 6 bit for the answer gives +17.9 [10.9, 25.0] on puzzles.
  - Step 246: paid inside the cap, XR reaches 90.0 / 87.5 at N8 .60 / .50, against X 66.5 / 58.2.
  - Step 247: one fixed width (3 or 4 bit) is beaten by 13 to 18 points.
  - Step 250: no answer token at 2 bit cuts unparsable JSON from 22.5 % to 1.8 %.
- **What that finding does not yet beat.**
  - The post hoc choice by kind of prompt: no lead at N8, and −9.0 [−13.0, −5.2] at N16 .50.
  - Its own label-free form: 83.0 at N8 .50, missing the frozen bar of 83.5.
  - Step 250's moment needs to know `</think>` up to 127 tokens ahead.

**Three days.** The project moved from hand orders to X on 12-27. On 12-28 it removed added forgetting on the user's word, and X fell from R's 86 to 58 at N8 .50. It then spent 12-28 and the first half of 12-29 on prices of state error (correction formula, six score forms, two fits, the reversal). On 12-29 05:29 it found that prices cannot matter much, because the misses are texts that do not end. Since step 224 the gains have come back by a route that looks like the forgetting that was removed.

**Root cause.** The weakest link is "what is known not reaching the choice". Text length was known to be the lever since 12-28 (step 142; the M rows; E-0187 r51, +1,422 tokens). So was the 2-bit code's 4.7 % loss (plan.md line 43). The search stayed on error prices for a day, and the retention account of XW is still a "risk to name", not a test.

**One change that would end it.** When an arm gains or loses more than 10 points, name every known side effect of its codec from plan.md (loss of old content, dither, correction) and give the control arm that isolates each. Do this before the next arm is built on it.

#### Records and time

- **GPU time lost is small.** r3482 and r3483 failed at the start (a head cannot re-enter the 8-bit store). r3450 to r3457 were withdrawn before starting, on p118's size argument, which saved 2.3 GPU-h. r3426 and r3427 were withdrawn while queued.
- **Step 240's fit started twice from a void start** (04:24). The same start may have made step 236's H, which cost about 14 GPU-h; the log marks it "to check". The fitted line is dead either way, so the check is not worth buying.
- **CPU replays decoded 2-bit rows without their dither phase** (03:59). It was caught and withdrawn before use.
- **Step 247 was launched in the same command as a check that refused it** (06:30). Held by hand afterwards; no harm. The fix is already named in the log: the check ends before the launch.
- **Step 248's first forecasts rested on a wrong premise.** "X ends the 162 heads at 2 bit anyway" is true at N16 .50 only. end248.py caught it before the run.
- **Disk quota.** 49 GB were left on /data-store1 at 09:40 and runs were refused for about five minutes.

#### Uncertainties

- I did not open the write-law code. I take from plan.md that a per-head loss can be set at X's widths, and I do not know whether it can change at a token that is not a multiple of 128.
- The 4.7 % and .14 % figures are the log's; I did not recompute them.
- The fit of the five arms to the retention account is my reading of numbers on file, not a measurement. Z and XW differ in more than which heads are at 2 bit.
- R and XR use different widths, so their near-equal scores are suggestive only.
- I made no literature search this round. The neighbours I rely on (2611.40077: faster decay shortens traces; 2612.29580: slow heads decide endless texts) are cited from the project's k73 to k76 records and were not opened by me. If the test passes, a prior check on "codec-induced forgetting priced with width" is owed before any claim.
- I ran no code and wrote nothing.

## D3 (direction)
- next: At N16 .50 test lowering only the inexpensive slow heads when memory first fills, alongside the running answer-write diagnostics. Derive any subsequent selection rule from measured retention and downstream token damage.
- why: The answer-write intervention is real, but the existing thinking histories leave too little room over the prompt-based rival. The delayed slow-only comparison separates two decisions that XE changed together and tests whether the mathematics gain can coexist with preserved puzzle reasoning.
- evidence: E-0194 r3264 and r3280 isolate the slow-head mathematics gain. r3488-r3489 give XE 352 normal closures and eight additional end-rule candidates out of 400, compared with 355 correct for prompt choice. r3496-r3499 reduce strict parse failures from 86 to 7 among 382 closed puzzles. read250.txt, oracle248.txt, oracle248b.txt, code/mk249.py.
- test: Run the missing delayed slow-only arm on the same N16 .50 items and seeds, with X allocating remaining bytes. Compare closure ceilings and later factual-token margins against XE and XW. If at least 363 outcomes remain recoverable, run matched answers and compare paired benchmark accuracy against prompt choice, X and the strongest fixed-state progressive-KV rival. Check immediate causal restoration on a small sample.; cost: About 2 GPU-hours for thinking, up to 2.4 additional GPU-hours for answers if justified, plus saved-output analysis and a small causal-switch smoke test.
- decide: If delayed slow-only preserves the mathematics gain and restores enough puzzle outcomes to beat prompt choice, derive and independently test a label-free retention-based allocation rule. Otherwise stop fixed-set timing variants at N16 and pursue online write sensitivity only where held-out token evidence predicts a decision the prompt policy misses.

### D3: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Make the next six hours about preserving useful information during thinking, while keeping the demonstrated benefit of higher precision during the answer.** Finish steps 251–253. In parallel, test whether delaying the cut of the **slow heads alone** until memory pressure requires it preserves the mathematics gain without losing long puzzles.

The strongest opportunity is at N16 .50. The project now has evidence that *when* a recurrent state is written matters enormously. It also has evidence that protecting answer writes alone cannot secure the lead. The missing decision is which memories can safely lose precision while reasoning is still underway.

I would run one additional natural-generation comparison at N16 .50 before building another score. At the same first-full-memory boundary as XE, lower only the slow, inexpensive heads identified by the existing calibration measurements, then let X allocate the remaining bytes. Compare against XE, which immediately lowers all 573 heads, and XW, which lowers the 162 slow heads from the start. Use the existing answer procedure for a matched diagnostic, followed by a causal implementation if the result warrants it.

The 162-head set is a diagnostic here. Its usefulness was discovered through graded experiments. A deployable selection rule still needs to follow from measured state dynamics and token effects, independently of those grades.

#### What changed in six hours

The review window produced two substantial advances. It eliminated an attractive but poorly exposed mechanism and found a much larger, experimentally controllable effect.

#### The previous recommendation was tested well

The 03:57 choice in `decisions.jsonl` asked whether the surprising preference for 2-bit over 4-bit state survives real consecutive writes, affects heads the allocator actually lowers, and improves allocation.

Step 242 answered the first two questions.

- The reversal survived on both original heads across four texts with 1,536 consecutive real writes.
- Taking the scale from the unrounded reference removed **91–92%** of their 4-bit state error. This supports the scale-feedback explanation.
- Only 0–2.9% of heads actually exposed to sustained 4-bit storage by X showed the reversal across the six deployment cells.

The earlier CPU decoding error involving the dither phase was found and corrected. The GPU evidence remained intact. The new exposure result justifies stopping before trajectory exchanges, despite the shorter replay than originally proposed.

The fitted price also received a fairer test. Its held-out log error improved from .709 to .284, yet plans selected by that price produced **6.1% more KL** than X on real schedules. Adding the remaining lifetime still produced 4.1% more. The separate age-aware calculation forecast at most 1.7% improvement, allowing eight queued runs requesting 2.3 GPU-hours to be withdrawn.

These are useful negative results. They distinguish an explanatory model of quantization error from a model that can choose better allocations.

*Evidence — `experiments/E-0194/log.md`, 03:59–05:29, r3430, r3442–3449, withdrawn r3450–3457, `read242.txt`, `read240b.txt`, `read243.txt`, `age243.txt`.*

#### The new finding is considerably stronger

The project isolated a failure that initially looked like lost reasoning. Many puzzles were solved correctly, but their JSON failed during output.

Step 245 showed that raising the 162 heads from 2 to 6 bits during the answer recovered 17.9 points on closed puzzles. Step 246 paid for that increase inside the memory ledger and retained a large advantage. Step 247 showed that keeping the same heads at one intermediate precision throughout did poorly on mathematics.

Then step 250 localized the damage further. On identical thinking histories, moving the precision increase from the block following `</think>` to the block preceding it reduced strict JSON failures from **86 to 7 among 382 closed puzzles**. The corresponding benchmark gains were 6.2 and 7.0 points.

That is a credible intervention on the timing of state precision. It establishes that the affected interval matters and that restoring precision later cannot reliably repair its consequences. Step 253 is appropriately testing how much of this survives with the subsequent wording held fixed.

There are two remaining qualifications. Step 250 anticipates the boundary by up to 127 tokens, and moving the boundary also changes some final thinking writes. An immediate increase when the closing token is observed remains unmeasured.

*Evidence — E-0194 r3459–3466, r3467–3470, r3496–3499, `read245.txt`, `read246.txt`, `read247_b60.txt`, `gap248.txt`, `read250.txt`, `code/mk250.py`.*

#### Why the next decision should move upstream

The most informative comparison is now a simple policy that reads the prompt and uses the already measured mathematics and puzzle configurations separately.

| Development setting | X | XR, selected 162 heads | Label-free 573 heads, early answer rise | Simple prompt choice |
|---|---:|---:|---:|---:|
| N8 .60 | 66.5 | 90.0 | 88.0 | **91.8** |
| N8 .50 | 58.2 | 87.5 | 83.0 | **88.2** |
| N16 .50 | 65.5 | 79.8 | Pending, different thinking schedule | **88.8** |

The prompt policy was assembled post hoc and deserves independent confirmation. Nevertheless, it is inexpensive, implementable and directly relevant to whether changing state precision during generation adds value. The user's December 28 15:50 concern about gains from weak utilization makes this comparison particularly important.

The remaining room for answer-only improvements is smaller than the strict JSON counts suggest. I checked the stored benchmark grades beside the diagnostic counts.

- At N8 .50, XR has 183 benchmark-correct answers among its 202 reanswered puzzles, with seven unfinished and twelve finished but incorrect. The strict diagnostic reports eighteen parse failures and one wrong grid.
- At N8 .60, XR has 183 benchmark-correct among 196, with two unfinished and eleven finished but incorrect.

Even recovering **every finished incorrect puzzle** while changing nothing else would take XR from 350 to 362 correct at .50 and from 360 to 371 at .60. The prompt choices already achieve 353 and 367. Those optimistic ceilings leave only 2.25 and 1.0 points, respectively.

For XE at N16 .50, I counted the raw thinking results. Of 400 texts, 352 close normally, eight stop inside thinking and forty reach the limit without closing. Even giving all eight exceptional cases full credit under the existing end rule, the ceiling is **360/400**, against 355 for the prompt policy. The answer run can establish useful recovery, but the thinking schedule already limits the maximum lead to 1.25 points.

These are ceilings on the particular interventions and saved histories. They say nothing against a better thinking schedule.

*Evidence — `read246.txt`, `read246_c50.txt`, `oracle248.txt`, `oracle248b.txt`, `kind248_b50.txt`, `read250.txt`, `code/read179a.py`, `code/grade246.py`; data-store `E-0194/b/results/side_246_yb{50,60}.json` and `E-0194/b/q179c50XE{0,1}.jsonl`, r3488–3489.*

**One reporting change would help immediately.** Have the diagnostic reader join each strict parse outcome to the actual benchmark grade and end-rule status. Report the recoverable benchmark errors alongside the mechanism counts. The two readers deliberately answer different questions, but their current separation makes it easy to overestimate the value of a repair.

#### The decisive experiment

There is already unusually good evidence for separating the time of the cut from the heads affected.

On December 28, step 220 lowered only the slowest 162 heads among the inexpensive 2-bit candidates on common prefixes. Mathematics rose from 27.0 to 71.5, with puzzles falling from 52.0 to 43.5. Step 223 reproduced the mathematics gain on calibration items, while another set of 175 slow heads at 3 bits devastated puzzles without improving mathematics.

Today, step 249 found that waiting until memory first fills at N16 .50 raises puzzle closure from 77.5% under XW to 86%, while mathematics closure falls from 96.5% to 90%.

That comparison changes **both the moment and the set of heads**. The missing combination is unusually valuable.

| Thinking intervention | At token zero | At first full memory |
|---|---|---|
| Selected slow heads | XW, measured | **Missing comparison** |
| All 573 candidates | XC, measured at N8 | XE, measured at N8 and N16 |

The first experiment should fill the upper-right cell at N16 .50. Reuse `mk249.py` with only the initial cut set changed, run the same queue afterward, retain the cap and existing two seeds, and verify the resulting schedules against the ledger. Record subsequent head cuts and KV changes because these are consequences of the intervention.

Before launching, freeze the following interpretation.

1. **Check the attainable result first.** Count normally closed texts, eligible end-rule cases and irrecoverable cuts. A two-point lead over the current 355/400 prompt comparator requires at least 363 potentially correct texts. Stop the expensive answer branch if that is impossible.
2. **Test the mechanism on common prefixes.** Reuse the existing calibration texts around memory pressure. Compare delayed slow-only, delayed all-head and X schedules. Measure effects on later high-confidence factual tokens, structured commitments and their logit margins, separately from ordinary wording. Use the same comparisons on mathematics and puzzles. Treat closure as a failure diagnosis.
3. **Demand a prediction before selecting a new set.** A plausible explanation is that the mathematics benefit depends on disturbing a subset of long-lived, inexpensive state, while the additional cuts destroy information still needed by downstream reasoning. If delayed slow-only preserves those later reads and retains the mathematics benefit, derive the selection rule from measured retention and damage per byte. Test it on fresh head groups and texts before calling it a contribution.
4. **Use natural answers as the verdict.** Require a paired advantage over the prompt policy, compare against the strongest fixed-state progressive-KV rival and X at the same cap, and confirm measured peak memory before a deployment claim. The initial development screen is insufficient for the final claim.

The proposed experiment is approximately two GPU-hours for the thinking screen, based on r3488–3489, and up to another 2.4 requested GPU-hours for the answer branch, based on r3500–3501. It can proceed alongside the existing runs.

If the slow-only intervention loses puzzle closure or still cannot clear the attainable-result threshold, stop searching this family of fixed head sets at N16. That would give the current online write-sensitivity investigation a much clearer question to answer.

#### Continuing the current course and the strongest alternative

**Keep steps 252 and 253.** They are the right inexpensive tests of the answer mechanism. Step 252 distinguishes groups of heads. Step 253 asks whether damage persists in fixed-text replay and whether an ordinary KL price sees it.

I would make one supplemental reading before interpreting step 253. The proposed comparison sums up to 512 subsequent tokens. The saved `q179c50V_w1..w8.json` specifications include texts with only 459, 665 and 681 tokens remaining from the answer boundary. Later interventions therefore have unequal observable horizons. Report the frozen result together with a common-horizon paired comparison and the number of eligible comma positions. In particular, compare L1 against L2 directly. Those rows most closely reproduce the accumulated low-precision history of the measured intervention. This requires no new replay.

Even a large positive result would explain why protecting answer writes helps. It would leave the reason for early low precision on mathematics unsettled. The entropy-drop candidate illustrates that danger. Step 244 initially obtained rank correlations of .816 and .821, then failed on eight unseen head groups, where ordinary negative KL ranked better. The prior failure argues for testing any new price on a genuinely unseen allocation before expanding it into a per-head estimator.

*Evidence — E-0194 `fork244.txt`, `fresh244.txt`, `code/mk252.py`, `code/mk253.py`, `code/read253.py`, r3502–3506; `process/consults/c176/mine.md`, log 09:40.*

**The strongest unmeasured alternative is a causal, immediate precision increase at the observed closing token.** This is worth a cheap engineering and mechanism test because the current 128-token boundary creates much of the measured damage. First establish whether the state store can switch independently of the KV block boundary under the same byte accounting. Then replay a small matched sample spanning the observed range of boundary offsets, with the immediate rule between the existing early and late controls. Measure the later comma logits and natural parse failures. If it recovers the early control, use it in the successful thinking arm. If it does not, the last thinking writes or other boundary-associated changes deserve attention.

I would prioritize that over an online predictor of the answer phase. The model already emits a usable event. Predicting it is valuable only if the necessary protection precedes that event.

The literature strengthens the need for this distinction. [ThinKV](https://arxiv.org/abs/2510.01290) already makes precision depend on the kind of reasoning underway for KV storage. [The recent recurrent-state precision study](https://arxiv.org/abs/2612.29580) documents increased budget exhaustion under reduced state precision across ten reasoning models. The project's particularly interesting evidence is the opposite response of some low-precision cuts on mathematics, combined with the irreversible damage of specific later writes. That is a stronger research claim than phase-dependent precision alone.

#### What has slowed progress over three days

On December 26, step 123 already showed how strongly the conclusion changed between natural and enforced endings. On December 27, the step 164–172 comparisons showed that much of the apparent gain over fixed-state rivals was reach. On December 28, the stronger progressive-KV plus mixed-state controls, the correction ablation and the user's interventions clarified that a more distinctive contribution was needed. Steps 220–224 then found a much larger behavioral effect than the correction itself.

The weakness has been **testing a promising explanation without first checking how much of the remaining decision it can change**.

Three instances point to the same remedy.

- Step 236's promising large-cut result was subsequently found to require more time at the lowered width than deployment usually provides. Partner p117 corrected the interpretation at 04:46 and prompted the real-schedule test.
- The c175 consensus relied on the claim that X already lowered the 162 heads to 2 bits. The subsequent `end248.py` check found only two such heads at N8 .60 and ninety at .50. The earlier statement was specific to the tight N16 plan. The proposed rule was correctly revised before launch.
- The prompt comparator surfaced through p120 at 07:29. The answer-recovery experiment then continued to be judged against thresholds that could be passed while losing to that comparator. The N16 closure count now makes that limitation calculable before the answers finish.

The practical fix is a short, automatically generated table attached to each proposed experiment and blind consultation. It should contain actual exposure by cap, the strongest simple comparator, the number of benchmark failures the intervention can touch, the optimistic recoverable gain and the cheapest missing comparison. These are already mostly available from saved schedules and grades. Asking the models for explanations after supplying that table should improve idea selection without reducing independent invention.

The project has made useful corrections quickly. I found no evidence that sustained GPU scarcity was the principal bottleneck this window. The 09:40 storage refusal delayed the next launches by about five minutes, resolved by the verified archive at 09:45. The more consequential saving was the 2.3 GPU-hours canceled after p118's attainable-gain calculation. Automating that calculation is more valuable than maximizing occupancy.

The assessment remains limited to development results, ledger accounting and the recorded runs available at review time. I found no established reason to invalidate the running experiments. Their scope and the eventual causal implementation still matter.


## The researcher's choice
{"review": "process/review/1229-0945", "time": "2026-12-29 09:52", "chosen": "own: D1's checks and exact-token rise (built only if step 251 or 254 leaves room over the choice by prompt), D3's missing arm now; D2 only as a question to the user", "why": "D1: read253 repaired (same horizon in every row); X itself loses 0.5 to 1.6 % of its closed and ended puzzles in the answer, against 14 to 42 % after bulk 2-bit cuts, so the rise repairs damage the bulk cut makes and is no gain for X alone. D3 fills the one missing cell of slow only / all 573 x token 0 / first full and counts attainable texts before answers are bought. D2 names the confound that matters most (2 bit may work as forgetting, 4.7 % a write), but its GPU arm adds forgetting to the write law, which the user ruled out (12-28 08:19 and after); it waits for their word", "test": "step 254 at N16 .50: at least 363 of 400 texts attainable, else no answers and no more timing variants of fixed head sets; step 251 kept >= 83.8, dead < 79.8; step 253 q >= 3 or <= 1.5 on a common horizon", "blockers": {"B1": "valid but small (40 texts, 459 to 1,883 tokens left after the boundary): read253.py now uses one horizon a text for all rows, min(512, tokens left after B1); changed before any output was read; the runs themselves are unaffected"}}
