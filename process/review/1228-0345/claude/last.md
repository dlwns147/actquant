# Research review 1227-2145 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-27 21:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1227-2145 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Finish the running core suite (f164f, f169, Arm R, cSG, P8, cU8/cU4), make the exact-window check an immediate two-step gate (fixed texts then N4 accuracy if <1 nat) on whether dynamic state lowering is an artifact of the 8.39 MB BF16 window, and run a 0-GPU-h CPU audit of why score R/I mis-ranks winning width plan A2 by 1.8x before launching any new score variants or 9B accuracy runs.
- why: The 256-token BF16 KV window (8.39 MB) is larger than the entire 7.60 MB state-lowering saving, K8 beat JK 328 vs 325 before hitting N4's cap, and 2611.38968 (cU8) fits N16 with an 8-bit state simply by omitting that window; meanwhile score R barely differs from sum-of-squares I (r=0.99) or a fixed ranking (0.4-2.4%) and rates winning A2 widths 1.8x worse than I.
- evidence: partner/p88.md (K8 328 vs JK 325 by deadline, 8.39 MB window vs 7.60 MB state, 0/128 f164f disagreements vs 3-stage rule); E-0194/log.md 21:20 (cU8 fits N16 without window), 21:36 (wid171.txt: A2 30.1/36.0 vs I 17.2/19.9 nats); read165.txt (JC 89.2 vs JK 86.2, +3.0 [0.8,5.2]); mainR164.txt & solve164r.txt (fixed@8192 +0.4 to +2.4% over R, R vs G r=0.989)
- test: Using joint166u.py, compare 8-bit state + 4-bit KV with exact window 256 vs 128 vs 0 (4-bit recent KV) on 16-32 fixed texts; if window=0 costs <1 nat/text, run fixed 8-bit state + progressive KV 4->3->2 with window=0 on N4 (200 items x 2 seeds) against Arm R and JK. In parallel on CPU, score existing width plans (A2, DB7, I7, G8, HX1017) to test whether one objective explains both widths and lowering order.; cost: ~0.5 GPU-h for the fixed-text window check, +1.5 GPU-h for N4 accuracy if it passes, 0 GPU-h for CPU width-score analysis (on top of already-queued Arm R and baselines).
- decide: If window=0 holds accuracy on N4 (within ~2 pts of Arm R/JK), tighten all caps by ~7.8 MB to remove the window artifact and re-evaluate joint lowering where fixed 8-bit state truly cannot fit (and test long-prompt token-0 forks); otherwise (window=0 hurts >2 nats or loses accuracy on N4), keep the 256-token window and current caps, drop R-vs-I micro-variants, and carry the surviving per-head greedy joint allocator (Arm R) with its CPU-reconciled state-width rule to packed-peak verification and 9B.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Finish the already-running core suite (`f164f`, `f169`, `Arm R`, and the user’s three baselines `cSG`, `P8`, `cU8`/`cU4`), but make the exact-window check the immediate gate on the entire dynamic-state claim—and stop spending GPU on minor score refinements (`R` vs `I`, middle widths, exact vs greedy) until two structural questions are settled.**

Specifically, for the next six hours:

1. **Run the exact-window kill test first (~0.5 GPU-h on fixed texts, then ~1.5 GPU-h on N4 if it passes):** Every dynamic arm so far holds a **256-token BF16 exact KV window = 8.39 MB**, which is *larger* than the **7.60 MB** freed by lowering all 768 state heads ([p88.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p88.md), [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md) 21:41). On N4, `K8` (8-bit state fixed) actually beat `JK` up to its memory deadline (`328` vs `325` right); `JK`’s entire `+11.2` point lead came from the 48 answers generated in the extra ~1,600 tokens bought by freeing 7.60 MB ([read168a.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read168a.txt), [p88.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p88.md)). Meanwhile, `2611.38968` (`cU8`, 8-bit static state + 2-bit KV) fits N16 with `2.8–3.5 MB` to spare solely because it keeps no 256-token BF16 window ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md) 21:20). Using `joint166u.py` (already in CPU test), measure 8-bit state + 4-bit KV with window `256` vs `128` vs `0` (4-bit recent KV) on fixed texts (~0.5 GPU-h).
   - **If 4-bit recent KV costs `< 1` nat/text:** immediately run fixed 8-bit state + progressive KV `4→3→2` *without* the 8.39 MB BF16 window on N4 (~1.5 GPU-h). If it matches `Arm R`/`JK`, then dynamic state lowering was unnecessary at the current caps; **tighten all caps by ~7.8 MB** (removing the artificial window slack) so that fixed 8-bit state genuinely cannot fit and joint lowering is tested where it is actually required.
   - **If 4-bit recent KV hurts (`> 2` nats or loses accuracy on N4):** the 256-token BF16 window is justified, `cU8` is expected to lose, and the current caps stand cleanly.

2. **Resolve the score-versus-allocation contradiction on CPU (0 GPU-h) while `Arm R` and the baselines run:** Two facts just landed that undermine claiming `R` as a standalone unified score:
   - **Width contradiction:** Both `R` and `I` score our winning final state-width plan `A2` (`30.1 / 36.0` nats) as **1.8× worse** than the sum-of-squares optimal plan `I` (`17.2 / 19.9` nats), yet `A2` beat `I` by `+5.5` to `+7.3` points in accuracy ([wid171.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/wid171.txt), [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md) 21:36). Thus `Arm R` still mixes two incompatible objectives (`A2` for final widths, `R` for lowering order).
   - **Order compression:** For lowering order, `R` vs `I` has rank correlation `0.988–0.989` (`2.8–5.4%` forecast damage), greedy is within `0.5–1.1%` of exact ILP, a single fixed joint ranking at 8,192 tokens loses only `0.4–2.4%` ([solve164r.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/solve164r.txt), [mainR164.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/mainR164.txt)), and `R` makes `0/128` different calls from a 3-stage rule on `f164f` ([p88.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p88.md)).
   - **CPU work now:** (a) Score the accuracy-labeled width plans on file (`A2`, `DB7`, `I7`, `G8`, `HX1017`) against candidate state objectives to see if one score can explain *both* final widths and lowering order; (b) compare `R` against the fixed joint ranking and 3-stage rule on the saved `f164f`/`f164h` forecasts. Hold 9B accuracy runs until the window gate and this CPU check settle what the method actually claims.

#### Comparison with current course and strongest alternative
- **vs. Continuing the current course:** The researcher’s `plan.md` Open decisions ([plan.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/plan.md#L1-L25)) already puts the exact-window check first and queues `Arm R` + the user’s baselines. The shift here is making the window check a **hard two-step gate (fixed texts → N4 accuracy)** that can redefine the caps, and **stopping further score/schedule micro-variants** (`R` vs `I`, middle widths, N8/N16 order-vs-order accuracy) until the cap is proven binding and the `A2`-vs-`R` contradiction is addressed.
- **vs. Strongest unmeasured alternative — Fixed 8-bit state + progressive KV without the 8.39 MB BF16 window (and, if caps are tightened or the window is needed, the long-prompt early-binding regime):**
  - *Window-free fixed 8-bit state* is the most dangerous rival because freeing `7.79 MB` from the BF16 window covers the entire `7.60 MB` state delta with zero state lowering. Its cheapest decisive test is the exact-window check above (`~0.5` GPU-h fixed texts + `~1.5` GPU-h N4 accuracy).
  - *Long-prompt early binding* (flagged in `1227-1545` D3, still unmeasured because all 32 calibration texts have 28–166 token prompts, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md) 16:17) is the strongest unmeasured regime where a dynamic joint score could beat fixed orders by a large margin: `157b` showed oldest/prompt KV blocks cost `~10×` more at long delay ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md) 18:33), so when a long prompt forces a cut near token 0, state heads vs prompt KV becomes a real trade-off. Cheapest observation: `~1` GPU-h fork of prompt KV `4→3` vs cheap state heads at token 0 on 8–16 long-prompt texts (buy only after the window gate settles the cap rule).

---

#### Progress

#### Last six hours (12-27 15:45 → 21:45)
The `1227-1545` chosen direction (`D1 D2 D3`) was executed and then pivoted twice in response to user feedback (16:34 gradual lowering, 19:29–19:35 per-head KV and state units, 21:10–21:40 exact baseline list):

- **What the last direction’s tests established:**
  - *Held-law KL screen (`Step 157a`, `r2117`):* Passed (`JS/JK 1.83 [1.65, 2.02]`, `JI/JK 1.87 [1.70, 2.05]`, Spearman `.964`), but trivial rivals `STATE LAST` (`.982`) and `bytes` (`.964`) passed too.
  - *Equal-byte exchanges (`Step 157b`, `r2164`; `Step 161`, `r2200`):* The price ordered `73–75%` of withheld exchanges right (beating `state last` by `+17` to `+21` pts), and cheap state groups beat KV `3→2` cuts in `82–84%` of exchanges. **Horizon failed** (`+2` to `+3` pts, CI crosses 0), retiring the timed-horizon claim.
  - *Gradual lowering on N8 (`Step 159`, `r2244`, [read159.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read159.txt)):* `GRAD` `89.0` tied `JLg` `88.8` (`+0.2 [-2.8, 3.2]`), `JL` `89.0`, and `JK` `88.0` (`+1.0 [-2.2, 4.2]`), confirming zero accuracy headroom under N8’s `89.8` ceiling.
  - *N16 ceiling (`Step 165`, `r2298`, [read165.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read165.txt)) & baselines:* `JC` (8-bit state never lowered, over cap) scored `89.2`, leaving only `+3.0 [0.8, 5.2]` over `JK` (`86.2`) but `+17.2 [12.5, 22.2]` over `K` (`72.0`). Published PM-KVQ on N16 scored `64.5` (`Step 160`, `r2199`). Fresh F16 `JKA - KAr` confirmed at `+10.5 [3.0, 18.0]` (`Step 156`, `r2138`). `K8` on N4 scored `82.0` (`-11.2 [-15.0, -7.5]` vs `JK`, `r2365`, [read168a.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read168a.txt)).
  - *Per-head KV + state calibration & packed kernel (`Step 164`):* `58–61%` of KV sensitivity log-variance lies inside layers (`p164h`, `r = .99–1.0` across halves). Packed per-head KV (`pkv164`/`attn164`, `r2312`) costs only `+0.7%` to `+1.1%` attention kernel time over per-layer KV. Discovering the one-time `1.6–1.9` nat/text floor ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md) 19:39) and using deployed-codec prices put KV and state on **one nat unit without a fitted exchange rate (`k ≈ 1`)**, linear (`exponent 1.10`) and additive (`A+K 0.99`, `K+V 1.14`, [exch164.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/exch164.txt), [refit164.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/refit164.txt)). Coherent-write price `R` fixed slow-head level bias post hoc (`1.35 → 1.12`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md) 21:29).
  - *9B gate:* Passed (`r2087`, 16:44); 9B accuracy held pending method stabilization.
- **What was left open or never tested:** (1) The first-token prompt-KV vs state-head fork (`plan.md` 15:52 `157b (b)`) was never run; (2) measured packed peak memory at N16 and for `Arm R` is still pending (all main arms use the BF16 KV store); (3) fresh maths and 9B transfer remain unmeasured; (4) `f169`, `f164f`, `Arm R`, `f164h`, `cSG`, `P8`, and `cU8`/`cU4` are currently running or queued.

#### Three-day arc and root cause where it stalled
- **12-24 → 12-25:** Established that `HX1017`’s lead comes from head-specific forgetting speeding completion.
- **12-26 → 12-27 06:00:** Nine joint nulls until `Step 142` decoupled bit-width from forgetting, unlocking `+4.8` to `+14.5` equal-ledger wins (`JK`/`JKA`).
- **12-27 15:45 → 21:45:** Built a real per-head gradual joint allocator (`Arm R`) and packed kernel, eliminating hand-set grouping and fitted KV-to-state conversion constants.
- **Root cause holding back a decisive contribution:** **The budget regime is both artificially inflated by an 8.39 MB BF16 recent-KV window and too loose to separate allocation methods on accuracy (`<= 3` pts ceiling room over `JK` on N16, `0.8` on N8), while the KL-based score (`R`/`I`) cannot predict the static state widths (`A2` wins accuracy despite 1.8× worse `R`).** Until the window artifact is tested (and caps tightened if it is unneeded), the project risks proving a dynamic state-lowering method whose entire accuracy gain could be matched by quantizing the 256-token KV window.

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

1. **Multi-part GPU sweeps launched before confirming exact unit/baseline specs (~12–16 GPU-h lost or superseded):**
   - `Step 161 main` (`r2214–r2223`, `r2226–r2227`, 10 N8 parts) started at 19:23 and stopped unread at 19:30 when the user moved KV units from 128-token blocks to layers/heads.
   - `K8` (`r2319–r2350`, 32 parts across N4/N8/N16) started at 21:08; N4 finished (`82.0`) and 12 of 16 N16 parts ran before the user clarified at 21:40 that the requested baseline was PM-KVQ’s layer-wise `4→3→2` rule (`P8`, step 172), not our oldest-block-first KV rule (~6–8 GPU-h of unusable N16/N8 parts).
   - `Step 159M` middle-width forks (`r2228–r2257`, `r2278–r2282`, 16 parts, ~4 GPU-h) ran on HX1017 groups before the one-time floor was discovered and before forecasting that middle widths save at most `0.3` nats (`log.md` 19:58, 20:07).
   - Minor duplicates/slips (~1.5–2 GPU-h): `p164h` duplicates `r2314–r2317` stopped at 21:02; `r2139` (`par194.sh` `&` quoting), `r2275` (missing sync), `r2284` (buggy smoke test).
   - *Why it could happen:* Full multi-length sweeps (10–32 parts) were queued immediately upon a user remark or idea without a brief spec/headroom check.
   - *One change that ends it:* Require a 3-line **pre-launch spec card** in `plan.md` (unit/baseline rule matched to user/paper, full byte breakdown, forecast headroom) and run only the smallest length class (N4 or 16-text fork) first before queueing N8/N16.

2. **Late discovery of the 8.39 MB BF16 window vs 7.60 MB state-saving arithmetic (0 GPU-h directly lost, but shaped 3 days of caps and misclassified `2611.38968` as "does not fit" until 21:20):**
   - *Why it could happen:* The 256-token BF16 window was baked silently into the ledger formula rather than itemized beside state and compressed-KV bytes.
   - *One change that ends it:* Print an explicit **byte-budget breakdown** (`state + compressed KV + exact window + queues = cap`) at the top of every arm/baseline spec in `plan.md`.

---

#### Material Uncertainties

- **Window sensitivity:** Whether quantizing the recent 256-token KV window to 4-bit (or shrinking it to 64–128 tokens) preserves reasoning accuracy is unmeasured; if it hurts, `cU8` will likely fail and the current caps remain valid.
- **Unfinished runs:** `f169`, `f164f`, `Arm R` (N4/N8/N16), `f164h`, `cSG`, `P8`, and `cU8`/`cU4` have no final outputs yet; if `Arm R` unexpectedly beats `JK` or `P8` by a large margin on N4/N16, the accuracy headroom picture shifts.
- **Generality:** Fresh maths (F16 is puzzles only), packed peak memory at N16, long prompts (>1K tokens), and Qwen3.5-9B accuracy remain unmeasured.
- **Scope read:** `PROMPT.md`, `root.txt`, `event.md`, `last.md`, `CHARTER.md`, `RESEARCH.md`, `process/goal_sources.md`, `prompts/gap.md`, `decisions.jsonl` (head), `experiments/E-0194/plan.md` (lines 1–80, 1400–1521), `experiments/E-0194/log.md` (lines 3380–3926), `partner/p88.md`, `prior/k49/answer.md`, `exch164.txt`, `refit164.txt`, `wid171.txt`, `read165.txt`, `read168a.txt`, `mainR164.txt`, `solve164r.txt`, `read159.txt`. Ran no project code, wrote nothing, opened no other review folder.

## D2 (direction)
- next: Let the price choose the state's last widths at a held forgetting law (A2F's, by refitted constants) and test that plan in the KV-only arm on N8 against KAr and JKA; main run R, baselines and the window check go on; no further order-against-order arms
- why: Order of lowering is worth about 1 nat (a tenth of a point) at these caps by five results, so no score can show there; the widths are the one decision where the price differs by 1.8 times, and the evidence used to decline it predates the held law of step 142
- evidence: read159.txt GRAD 89.0 / JLg 88.8 / JK 88.0, ceiling 89.8; r2298 JC - JK +3.0 [0.8, 5.2]; solve164r.txt exact 2.9, state last 3.5, KV only 253 nats; wid171.txt A2 30.1 / 36.0 vs R 16.9 / 19.4; plan.md 712 step 99 +7.3 natural, +2.8 enforced; log 19:46, 21:36
- test: price-chosen widths + A2F law vs A2 + A2F law: law check, then KL and sure-token loss on 32 fixed texts, then KV-only N8 400 texts paired with KAr (r2072); cost: about 1.5 + 0.5 + 2 to 3 GPU-h
- decide: if +3 or more over KAr with the interval above 0 then the score sets the bits, the fixed-state rival is upgraded and joint is read against it; otherwise the noise price does not order plans by accuracy even at a held law: add the missing term (key-copy, closing) and claim law + lazy lowering with a forecast

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1227-2145

#### Recommendation

**Stop testing the score on the order of lowering. Test it on the bits instead: let the price choose the state's last widths at a held forgetting law, and run that plan where those widths are live for the whole text (the KV-only arm).** The main run (arm R) and the baselines the user ordered go on beside it.

**Why order is closed.** Five results in this window say that any lazy, sensible order gives the same answers at these caps:

- Step 159 (`read159.txt`): GRAD 89.0, JLg 88.8, JL 89.0, JK 88.0, against a ceiling of 89.8. Texts past the first lowering in both arms: 294 / 293 right.
- N16 ceiling (r2298): JC − JK is +3.0 [0.8, 5.2], about one interval half-width.
- Solver (`solve164r.txt`): exact 2.9, greedy 2.95, one fixed ranking 3.0, state last 3.5 nats at N16. KV only is 253 and static 423.
- Reinforcement term (`wid171.txt`, `mainR164.txt`): R and the sum of squares give nearly one plan (rank correlation .99, 2 % in price).
- Kernel and unit choices cost nothing either way (r2312).

On file, about 125 nats went with about 10 points (KV only against joint at N8). So every order question is worth a tenth of a point. Arm R will beat the published arms, but so would JK; it cannot show the user's "how".

**Where the score does make a large call.** `wid171.txt` prices A2 at 30 to 36 and the price-chosen plan at 17 to 19 per 2,048 tokens, at equal bytes. In a KV-only arm the state sits at its last widths from token 0. My arithmetic from the N8 forecast (KV only about 125 to 130 nats with A2) puts the price-chosen plan near 70. That is a forecast of roughly +3 to +5 points over KAr (83.0), which would bring the fixed-state rival close to JKA (89.8).

**Why this was not run.** At 19:46 and 21:36 the log declines it because "older gradient plans lost accuracy to HX1017" and "A2 gave more right answers than the squared-cost plan (step 99)". Those comparisons were made while the forgetting moved with the widths:

- Step 99's lead was +7.3 natural but +2.8 with the enforced end (`plan.md` 712), so mostly stopping.
- Step 112 / 114's I7 lost 12.3 with assembled constants, not a held law.
- Step 142 removed exactly that confound at 06:09.

I found no arm with price-chosen widths under a held law. If one exists, this recommendation falls.

**Against continuing.** Continuing gives the baseline table tonight, which is needed. But its fixed-state rival uses A2, a plan the project's own price calls 1.8 times too noisy. A reader, or the user, can ask why the fixed state was not the best one.

**Strongest alternative: a class where the cap binds for most of every text.** The user asked for this on 12-27 03:0x. Its cheapest observation is free: rerun `solve164r` with every text running to the limit. If state last or a fixed ranking then sits 20 nats or more above greedy, build a long-item panel. From the present 16 to 94 % gaps on 3 to 4 nats, I expect it will not.

#### The test

1. **Fit and check (about 1.5 GPU-h).** Fit constants so the price-chosen widths carry A2F's law, as was done for U6 / U4 in step 159B. Check on unused texts with the same .03 limits.
2. **Precheck (about .5 GPU-h).** On 32 fixed texts from token 0, measure KL and sure-token loss for the price-chosen plan against A2, both at the held law. Stop if the measured damage is not at least 25 % lower.
3. **Accuracy (2 to 3 GPU-h with refill).** KV-only arm on N8, 400 texts, paired with KAr (r2072) and JKA (r2015). Freeze the forecast first.

- **If it gains +3 or more with the interval above 0:** the score chooses the bits. The fixed-state rival is upgraded, and joint against it shows what timing really adds.
- **If it is flat or loses:** the noise price does not order width plans by accuracy even with the law held. The score then needs the term it misses (step 112's key-copy slips, closing), and the method is claimed as law plus lazy lowering with a calibrated forecast.

#### Progress

**Six hours.** The score became a calibrated damage forecast:

- Damage is linear in the price (exponent 1.10) and adds over units (.99, 1.14) (`exch164.txt`).
- KV and state share one unit with no fitted constant (refit164: .7 to 1.4 of forecast, post hoc).
- A one-time floor of 1.6 to 1.9 nats was found and removed from the prices.
- Slow heads are under-priced by write reinforcement (post hoc; f169 is running).
- Head-wise KV widths are cheap in the kernel (+1 %), and a packed store and refill now work.
- Rivals: PM-KVQ at N16 is 64.5, and K8 at N4 is 82.0.

Against the goal, no arm of ours beat a simple order.

**Last direction (D1 D2 D3).**

- 157a passed, but state last (.982) and bytes (.964) rank as well.
- 157b and 161 ordered 75 % and 73 % of exchanges, but no better than a ranking without horizon, so not passed.
- "+3 over JKA where schedules differ" was tested once (GRAD − JK +1.0) and is open.
- The 9B frozen forecast was not done.

**Three days.** The arc ran from who ends, to the forgetting law, to the first joint win, to finding that laziness carries that win.

**Root cause.** The problem as posed (floor caps, which order) has almost no accuracy left in it. The one decision with room, the last widths, is still set by an older rule on evidence that step 142 voided. This is the 15:52 lesson recurring: only the order line was reopened. The change: each stopped line in `plan.md` carries its stated reason, and a result that removes a reason lists every line it reopens.

#### Lost or bought twice

- **Units the user had already rejected.** Forks and arms in 157b, 159, 159M and 161 used head groups and token blocks. G-62 (12-17) said head level only. Prices had to be redone per head (p164h), and 161's main run was stopped unread. My rough count is 12 to 18 GPU-h partly reusable. Cause: the rejected designs (groups, stride 1, 2-bit base) are not in the standing-rules line of `RESEARCH.md`. Put them there.
- **Baselines relaunched on a misreading.** K8 was not the arm asked for; its N16 parts are unread (about 5 GPU-h). The user corrected the baseline set five times between 21:06 and 21:40. Cause: arms were launched before the definition was said back. The Queue table of 21:4x fixes this if it is confirmed before launch.
- **Step 156.** About 6 GPU-h on a replication the user called unrelated. All three reviews, mine included, had said to finish it.

#### Uncertainties

- The 70-nat and +3 to +5 figures are my arithmetic, not a solver run.
- 2-bit heads may not hold the law; the fit in step 1 will show.
- cU8 (8-bit state, 2-bit KV, no exact window) may tie ours at N16. The window check (first in Open decisions) should not wait for the port.
- Arm R's spec shows `cmp2: A2`; I could not confirm whether A2F's loss is on.
- I made no literature search; priors k46 to k49 are from today.

## D3 (direction)
- next: Finish R and the three requested baseline families. Establish whether immediate KV compression lets an 8-bit PW state reach the same full generation limit, then compare that control against R at N4 before extending to N16.
- why: The entire observed N4 lead over fixed 8-bit state comes from later answers. The exact KV reservation may be large enough to remove the need for state lowering. Resolving that determines where a joint allocation method is actually valuable.
- evidence: E-0194 r2365, read168a.txt and partner/p88.md: JK 325 versus K8 328 by the common deadline, then 48 additional JK answers. mk138b.py and mk168.py: exact reservation 8388608 B versus state saving 7600384 B. r2244: searched order +0.2 [-2.8,3.2] over gradual state-last. mainR164.txt: R and G rank correlation about .99.
- test: Walk the actual per-token ledger including partial blocks and conversion storage. Compare exact versus immediate KV compression with state, codec and prompt handling held constant on fixed texts. If feasible, generate paired N4 answers with fixed 8-bit state and R using the same KV implementation, report correctness by the old deadline and at 5120 tokens, and measure peak. Separately test R against the staged ranking only on real disagreements.; cost: CPU ledger and existing-grade analysis first. Budget about 1 GPU-hour for the fixed-text screen and 2 to 4 GPU-hours for the conditional N4 comparison, depending on port throughput. Existing baseline and R jobs continue.
- decide: If fixed 8-bit state reaches full length and matches R, move joint research to a cap where strong fixed-state storage demonstrably fails. If R wins at equal opportunity and peak, extend to N16 and isolate the allocation decisions responsible. If immediate compression cannot preserve quality or fit, retain the window and quantify the value of the extra tokens.

### D3: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Find out whether joint allocation still earns accuracy when a fixed 8-bit state can afford the same generation length.** Continue the requested baselines and the main head-wise run. Give the next available experimental capacity to the cheaper KV window test already proposed at 21:43.

This is the most consequential question raised in the last six hours. The project may have discovered a useful general allocation method, or it may have discovered how to recover memory unnecessarily reserved by its own KV implementation. The answer changes both the strongest baseline and the research contribution.

The decisive observation comes from N4. The joint recipe JK scored 373/400 against 328/400 for an 8-bit fixed state with progressive KV. But **by the fixed-state arm's generation deadline, JK had only 325 correct**. All 48 additional correct answers came later (`E-0194/partner/p88.md`, `read168a.txt`, r2365).

Buying those tokens is a legitimate benefit under the user's fixed-memory objective. The question is whether lowering state is necessary to buy them.

#### The next six hours

1. **Finish R and the three requested baseline families.** Follow the user's 21:32–21:40 clarification in `process/goal_sources.md`. These are the memory-fitted static GGA+PW split, the published joint quantization port, and PM-KVQ 4→3→2 with fixed 8-bit state. Preserve the same items, prompts, caps and grading. Report the actual state and KV widths, generation limits and peak memory.

2. **Establish the strongest feasible fixed-state control.** Use the new immediate-quantization implementation in `code/joint166u.py` to assess the cost of compressing recent KV. Retain the deployed 8-bit state with PW for this comparison. Hold the KV quantizer, basis and prompt treatment constant between the two window variants. Compare 4-bit recent KV against exact recent KV on the same fixed texts, then check the actual final 2-bit storage requirement and the conversion path.

3. **Generate the decisive comparison on N4 first.** If the cheaper implementation preserves quality and fits, compare R against fixed 8-bit state with the same compressed KV implementation and the same full 5,120-token allowance. Use paired natural answers, count unfinished answers as wrong, and report correctness by the old deadline alongside final correctness. Repeat at N16 if the conclusion could change the method.

4. **Test the score only where it changes a decision.** Compute the disagreement between R and the simple staged allocation identified by p88. On the disagreements, compare the two choices from the same partially compressed history on withheld texts. If there is little disagreement or no measurable advantage, retain the simpler order. The user's 18:02 clarification explicitly permits the search to rediscover a simple policy.

The first two observations can proceed while the baseline jobs run. There is no reason to wait for the whole accuracy table before determining which scientific claim is still available.

#### What changed in six hours

The last review's chosen direction was substantially executed. It established that a common damage measure contains useful information. It did not establish that the proposed time-dependent search is responsible for better answers.

| Question | Evidence | What it establishes |
|---|---|---|
| Does the proxy recognize the benefit of delaying state compression? | r2114–r2117, `read157.txt`. JI/JK damage 1.87 [1.70, 2.05], JS/JK 1.83 [1.65, 2.02]. | Yes, including the controlled timing comparison added at 15:52. |
| Does the proxy earn its time dependence? | `exch158.txt`. 75% correct exchanges against 73% without horizon, difference +2 [−4, +2]. r2200 on A2 gave +3 [−3, +7]. | Unresolved. The earlier price beat state-last, but a fixed ranking retained most of its value. |
| Does searching improve generated answers? | r2244, `read159.txt`. GRAD 89.0%, gradual state-last 88.8%, JK 88.0%. | Open. The over-budget reference reached only 89.8% on N8. |
| Does the automatic joint recipe generalize? | r2138, corrected 18:35. Fresh F16 puzzles, 100 items × two seeds, JKA 84.5% against KAr 74.0%, +10.5 [3.0, 18.0]. | A real replication of the joint recipe. Fresh mathematics and the searched method remain untested. |
| Are individual heads worth considering? | `log.md` 19:46 and 21:10. Within-layer variation accounts for 78–81% of state log-price variance and 58–61% of KV log-price variance. r2312 measured about 1% extra attention-kernel time. | Strong justification for head-wise decisions. The withheld KV head damage test was still outstanding at the last recorded update. |
| Is the 9B engine usable? | r2087, 16:44. The amended comparison against Hugging Face's own numerical variation passed on six other prompts. | The engine gate passed. Transfer of the allocation rule has yet to be demonstrated. |

The most informative negative result is in `exch164.txt`. The first head-wise cross-memory price got only **39% [33, 44]** of state-versus-KV 4→3 exchanges right, against 86% for state-last. For the additional 3→2 cut it got **100%** right, against zero for state-last.

There is a substantial signal here. Cheap state heads can be cheaper to lower than a second KV cut. But a two-stage rule already captures much of that signal. The project needs evidence that the numerical price improves decisions within the difficult boundary between the two memories.

#### Why the window question now comes first

The project's own ledger makes the alternative unusually promising.

The current cap includes an exact KV reservation of 8,388,608 bytes. The difference between the fixed 8-bit state and the low state is 7,600,384 bytes (`code/mk138b.py:7`, `mk168.py:1–3`). The cap itself is constructed from the low state, the exact reservation and the final compressed blocks (`mk140.py:1–10`).

There is an important qualification to p88's otherwise convincing observation. Its calculation assumes that eliminating the window requires only one additional compressed block. The actual block count is `max(0,(n-128)//128)` (`mk107.py:10`). Depending on the final token position, representing all tokens can require **up to two additional blocks** if the implementation reserves complete blocks. Two 598,016-byte blocks would exceed the available saving by approximately 408 KB before the small cap allowance.

The immediate per-token implementation offers a credible remedy. It charges 4,608 bytes per token at 2 bits and does not retain an exact window (`mk166u.py:1–10`). The fixed-state control therefore deserves an exact per-item feasibility calculation using its actual representation. A successful 4-bit replay alone cannot establish that the full generation limit fits.

There is also a quality confound to avoid. The published joint port changes KV quantization axes, the rotation treatment, state arithmetic, state feedback and prompt handling (`joint166u.py:1–8`). Its accuracy is valuable as a published-method comparison. A direct difference between that port and R cannot isolate the window.

The [original KIVI paper, §4.2.3](https://arxiv.org/pdf/2402.02750) independently motivates checking this assumption. It studies residual length and group size separately and reports substantial sensitivity to group size on GSM8K. The best window for this model and codec remains an empirical question.

**What each outcome changes**

- **Fixed 8-bit state fits and matches R.** The high-value advance is a better KV representation at these caps. Keep the joint solver available and identify where state compression becomes necessary after removing avoidable storage. Establish that regime analytically before buying another large run.
- **It fits but loses to R.** This is much stronger evidence for joint allocation. The accuracy benefit survives equal generation opportunity. Proceed to N16 and isolate which head decisions earn it.
- **It cannot fit, or immediate quantization causes substantial damage.** The exact-window reservation has an observable value. Continue R under the existing constraint and report how much of the gain comes from additional tokens versus improved correctness at the common deadline.

The same deadline decomposition should be applied to P8 immediately when its grades arrive. It costs no generation.

#### What the preceding three days explain

The project has repeatedly found that a useful error model and a useful allocation are different achievements.

On December 25, r1095 showed that changing the recurrent forgetting law alone recovered +20.9 points of the deployed +22.1-point difference between HX1017 and DB7 on 746 unused items. This was excellent causal evidence. It identified a large effect and isolated what produced it.

On December 26, r1404 showed that a better deployed-error model improved a measured intermediate quantity, yet r1502 found its generated-answer advantage to be +2.2 [−0.9, 5.4]. Equal weighting of calibration windows produced a clearer +3.3 [0.3, 6.3]. The choice of calibration objective mattered as much as the sophistication of the measurement.

On December 27, the project established a genuine dynamic benefit. Step 142 recovered +7.0 [4.6, 9.4] when the forgetting law was held. Step 144 at N16 obtained 86.2% against 72.0% for KV-only narrowing, +14.2 [9.2, 19.5]. The early advantage repeated before JK's first KV lowering on seed two (`log.md`, 11:43). That earlier result matters because it prevents overgeneralizing the new N4 deadline finding. Starting with a better state really does help against a state that starts low.

The unresolved comparison is against a **strong state that starts high and can remain high**.

This also explains why the project should resist drawing a large conclusion from the new reinforcement score alone. At 21:29 the researcher found that successive rounding errors reinforce in slow-forgetting heads. Step 169 is a well-designed test of that mechanism because it matches two sets on the older squared-error score and bytes while predicting a 1.5–1.7 damage ratio.

Yet `mainR164.txt` already shows R and G have roughly .99 rank correlation. `wid171.txt` and the 21:36 log find only about a 2% forecast improvement in final widths, while A2 receives a markedly worse forecast despite having produced better answers in Step 99.

The problem is no longer a shortage of plausible mechanisms. **The weak link is choosing a mechanism because it explains measured damage before establishing that correcting it changes a consequential allocation.**

#### Comparison with the other directions

#### Continuing the current course

Continue the main R run and the requested baselines. They directly answer the user's outstanding question and are justified even if Step 169 fails.

The claimed contribution should remain narrower until the comparisons arrive. R's forecast advantage over state-last is 93.6% at N4, 35.7% at N8 and 15.6% at N16. Against a fixed ranking chosen at 4,224 tokens, its advantage at N4 is only 0.2%. Against the 8,192-token ranking at N16, it is 2.4% (`mainR164.txt`).

These are forecast differences under R's own objective. They provide a useful way to select experiments, with no demonstrated conversion into accuracy points.

#### Strongest alternative — learn the boundary between state and KV

The best unmeasured alternative is a deliberately simple head-wise policy that uses stable within-memory rankings and learns only where the two rankings should interleave.

This follows directly from the evidence. The layer score, the old fixed ranking and PM-KVQ sensitivity all achieved 94% on the same layer contrasts. The fixed head ranking agreed with the proposed score on 64/64 planned contrasts. Partner p88 found zero disagreements in 128 fresh first-cut forecasts between R and a staged rule. The researcher accepted that finding at 21:41.

The cheapest useful observation is therefore to enumerate **actual conflicting choices under the cap**, especially state versus 4→3 KV, before running further broad sensitivity sweeps. Compare R against the staged rule on withheld histories where the predicted ordering differs. Require a paired advantage in measured damage and evidence that the affected choices occupy a meaningful part of generated sequences.

If it succeeds, the research contribution becomes a defensible cross-memory decision rule. If it fails, a simple policy may be the right answer. Both outcomes are preferable to spending another accuracy campaign distinguishing almost identical schedules.

The window experiment takes priority because it determines whether that cross-memory boundary is reached at all.

#### What slowed progress and how to prevent it

Two recurring causes account for the consequential avoidable work.

**The experiment description failed to preserve the user's baseline specification.** At 21:06 the user explicitly mentioned PM-KVQ with state fixed at 8 bits. The recorded interpretation shortened that to progressive KV on a fixed state. `mk168.py` consequently implemented oldest-first lowering. The distinction had already been established at 19:24 in `process/goal_sources.md`. The user corrected it at 21:40.

Eleven completed N16 K8 parts consumed **2.68 GPU-hours** in `E-0194/jobs.jsonl` (r2321, r2329–r2332, r2335–r2340). The incomplete arm will not be read under the 400-text rule. N4 remains useful because it exposed the deadline effect. The replacement P8 implementation was promptly launched.

The durable fix is to have one comparison specification for each requested baseline, containing the paper or implementation, state codec and width, KV quantizer, conversion rule, width sequence, exact-window treatment and budget. Generate the dispatch description and results-table label from that specification. The conflicting K8 entries in `RESEARCH.md` Now and Queue illustrate why an informal arm name is insufficient.

**The score-validation process selected easy contrasts and reused a common noise floor incorrectly.** Steps 157b and 161 initially priced a once-per-text floor once per unit. The correction at 19:39 withdrew the forecast percentages. In Step 159M, the corrected post hoc reading changed exchange accuracy from 58% to 94%, with the independent audit at 20:07 supporting the recalculation. The project now understands this particular floor. The broader issue persists when the score and the simple rival predict identical decisions.

The durable fix is to require a pre-run table showing the reference against itself, separate and combined interventions, the competing policies' disagreement count, and their predicted effect on feasible schedules. That would have exposed both the repeated floor and the non-discriminating fresh-text gate before interpretation.

The team has already improved execution through refill, head-wise packing and use of additional cards. The 20:19 estimate reduced simulated N16 work from 5.2–5.7 to 3.0–3.5 GPU-hours with refill. I found no reliable basis for charging a specific amount of additional idle GPU time. Better experimental selection presently offers a larger credible gain than further dispatch optimization.

#### Remaining uncertainty

The latest available experiment log ends at 21:43. I have treated R, the fresh first-cut comparison, Step 169, the within-layer KV damage test and the new published baselines as pending wherever their completed readings were absent. I have not run project code or inspected other reviewers' directories.

The existing progress is substantial, but acceptance under `CHARTER.md` still requires matched measured peak memory. Ledger feasibility and isolated packed-kernel tests do not independently establish that condition for the new arms. The published joint port's lack of error feedback and its other implementation differences should accompany its result.


## The researcher's choice
{"review": "process/review/1227-2145", "time": "2026-12-27 21:54", "chosen": "D1 D2 D3", "why": "All three say the order of lowering has no room left at these caps; the two open points that change the claim are (1) whether the 8.4 MB exact KV window makes the need to lower the state (D1, D3) and (2) whether our score can choose the state's bits, tested at a held forgetting law (D2: the step 99 evidence against it was taken while the law moved with the widths). R and the user's three baselines go on. No new order-against-order arm.", "test": "Window: fixed texts, 8-bit state + 4-bit KV, exact window 256 / 128 / 0, same codec, basis and prompt handling (not the published port's), with a per-item byte walk for the last token; under 1 nat a text -> N4, fixed 8-bit state + KV 4>3>2 without the window against R. Widths: score's widths against A2 at A2F's law: law check, 32 fixed texts (stop if damage not 25 % lower), then KV only N8 against KAr, +3 with the interval above 0 upgrades the rival and credits the score"}
