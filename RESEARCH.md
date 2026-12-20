# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 23:47 KST (PI on gsai-login-2, gs15 + Slurm; kit 122ec3c)

## Now
- Goal status: G-80 state cost model beats published state modeling: NOT MET; KV cost model: NOT MET. Best: DP over GGA's own 2K Eq. 8, credited to the allocator: against the GGA+PW rule 7 MB +27.8 MATH / +37.7 Zebra (E-0168); 9.1 MB MATH +1.5 n.s., Zebra +3.5 [0.03, 7.05]; 10.1 MB the rule nominally ahead. Cycles completed: 0. Closed since the last strategy review: 1 (tbr1).
- Plan: G-80: 1220-0838-G_80 (referee's plan A revised, agreed 08:5x; user G-106): S1 rounding contest E-0173 + E-0175 published Weyl/SR at HX1017 widths; S2 2x2 restore from prefill (DB7 vs fp32 state x K3 vs bf16 KV, E-0176); S3 mid-history cache swaps at 2K/8K; S4 E-0174 A1 only if S2/S3 support a post-conclusion state exit effect.
- Method in use: ours = none; running recipe = DP over GGA 2K Eq. 8, menu {2,3,4,6,8}, four-head screen at >= 4 bit; KV = uniform K3.
- Math target: equation from widths to a benchmark-free state cost that orders equal-byte plans better than Eq. 8. E-0168 reading (process/readings/E-0168-p4): next derivation = first-passage split (stop after a correct answer vs path change), for the replan.
- Scope (user G-99, 12-20 05:0x): long-input tasks deferred; long output (MATH, ZebraLogic) only; RULER guards in E-0169/E-0170 read as not measured.
- Reply owed: none. G-97: codec may change if hardware-friendly. Kit 3535a09 (12-20 06:2x).
- Watch --ok: /data-store1 94 % (nothing deleted).
- Ruled out: stride 1 (G-51), 2-bit-base costs (G-57), head groups in state costs (G-62), gradient costs as OUR method (DEC-1217-d), KV first (G-81), JSD as the required score (G-87).
- Open decisions: DEC-1216-b, -c, -d, DEC-1217-d.
- Regular check 06:4x: Now rewritten (TIDY), dtidy started, kit issue filed on the finalize path.
- Scored 06:42, E-0170 fin (same items/seeds as E-0169 p5, DB7 rows shared; RULER deferred): MATH quad 68.4 vs DB7 52.2 (+16.3 [14.0, 18.5]), iid 64.0 (+11.9); Zebra quad 70.7 vs 68.4 (+2.3 [-0.8, 5.5]), iid 64.7 (-3.8 resolved); caps fall 12-18 pp in every arm, but Zebra finished-item accuracy falls 97.5 -> 85.7 (quad) / 81.9 (iid). Locked script prints unresolved (empty RULER); MATH+Zebra rule: useful gain. Prediction +1-5 pp missed in size (3x). Files: experiments/E-0170/results/probes/fin.md.
- reading E-0169-p5 (PI, own, before Codex): shows: a plan chosen by the free-generation exit rate on the original prompt (HX1017) beats the Eq. 8 DP incumbent by +14 / +10 pp at equal bytes; selection-by-exit-rate (no benchmark) is a benchmark-free price candidate that orders plans better than Eq. 8 on this panel / caveats: post hoc (it was the control), one selector draw, SHAM = DB7 rows identical on Zebra (check), HX1017's origin (E-0159 plans159) and Eq. 8 5.38 vs 1.87 / next: confirm on an unread manifest with HX1017 vs DB7 frozen, plus the exit-rate selector as a method (derivation of why exit rate predicts accuracy: cap-zero identity). Codex astra reading started 06:41 (process/readings/E-0169-p5).
- reading E-0170-fin (PI, own): shows: subtracting dither on the 2-bit heads removes much of the cap excess on MATH (zero bytes) but makes finished Zebra answers wrong more often: two effects of opposite sign / next: split MATH by length bin and read the Zebra wrong-finished outputs before any adoption; check quad + HX1017 together; speed cost (30 vs 21 ms state kernel) vs the 6k tok/s bar. Codex astra reading started 06:4x (process/readings/E-0170-fin).
- Tidy 06:42: dtidy failed (lost D-152, D-141 lines): directives file not replaced; merge by hand later, not retried.
- Reading E-0169-p5 (Codex astra, 06:43, process/readings/E-0169-p5/reading.md): winner none; A1/B1 stopped; HX1017 +14.1 / +9.8 is an open opportunity; next = one cause analysis on the existing 512 x 2 selector rows (why the empty-history selector picks HX1017, zero generations) -> replan. PI's own adds a confirmation of HX1017 vs DB7 on unread items; both go into the replan after the E-0170 reading.
- Replan 06:46: 1220-0646-G_80 (Codex astra writes blind; PI draft process/plans/G-80.draft.md: deficit = termination failure, S1 idea cycle, S2 2x2 {DB7,HX1017} x {rtn,quad} confirmation, S3 rescue/damage split). Review 1220-0635 answered (DEC-1220-h, all six taken). Question owed to the user: allowed slowdown for the dither (G-97 hardware-friendly).
- Plan 1220-0646-G_80 06:5x: Codex's blind plan = S1 idea cycle on a width-to-successful-completion model at a fixed codec, new common plan pool incl. HX1017/DB7, empty-history rule on disjoint prompts; PI's adds a 2x2 {DB7,HX1017} x {rtn,quad} confirmation and a stored-row rescue/damage split. Differ on the codec arm -> referee (astra) running.
- Running 07:5x:
- E-0169 and E-0170: all runs ended, read (process/readings/E-0169-p5, E-0170-fin); their next steps are folded into 1220-0646-G_80 S1 and E-0172.
- Closed 12-20: E-0169 (A1 rejected; finding HX1017 +14.1/+9.8), E-0170 (quad dither MATH +16.3, Zebra finished accuracy -11.8); outcome lines and observations written.
- Next: when E-0172 releases gs15 GPUs 1-7 (~11:00) and E-0171 GPU 0 (~10:00), move E-0173 / E-0175 qualification and scoring to gs15 (Slurm RTXPro6000 queue too slow); cancel their pending Slurm jobs then.
- Idea cycle 1220-0646-G_80-S1 ended 07:18: every remedy (A1, A2, B1, B2) forecast below HX1017 -> no trial (process/ideas/1220-0646-G_80-S1/select.md). Replan 1220-0719-G_80 started (Codex astra blind; PI draft: S1 codec idea cycle on computed rounding, user G-104). E-0171 (GPU 0) and E-0172 (GPUs 1-7) continue.
- Review status: 1220-0635 NOW findings (F2, F3) answered in DEC-1220-h (review.py owed prints none); E-0171 call active, GPU 0 memory held while profiling.
- Running 08:5x: E-0176 p1 panel frozen (360 MATH by level + 183 fresh Zebra, LOCK176), chain176 waits for gs15 GPU 3 (E-0172 tail), ~5 GPU-h; E-0175 p3 launcher waits for GPU 6; E-0171 gs15:0; E-0172 all gs15 GPUs until ~11:00; E-0173 p2 / E-0174 p2 on Slurm.
- Results 08:02: E-0173 p1 built SR-q and B2 + lock, all GPU stages queued on Slurm RTXPro6000 (estimates 21:17 today to 05:49 tomorrow); E-0175 p1 pinned 2609.39185 (Weyl u = {o + t(phi-1)}, nothing subtracted on read) and plain SR, built, not qualified (Slurm cap full); E-0174 p1 failed its Stop-if: A1 projects 46-368 GPU-h vs 18 for two iterations (projection, not a measurement) -> Codex reading (sol) started.
- Next ~08:35: `plan G-80 <draft> process/plans/G-80.question.md` (user G-106: establish causally that state / KV error makes answers not end; Codex blind) once the words are 10+ min old.
- Plan 1220-0838-G_80 (user G-106 question, Codex astra blind): PI draft = S2 restore arms first (fp32 state / bf16 KV restored at T on capped and finished DB7 traces; A0 vs K3-only vs state-only on 200 MATH items), S1 idea cycle on the measured cause, S3 first-passage derivation. E-0173/E-0175 (codec arms) and E-0174 p2 continue under 1220-0719-G_80 until the new plan is agreed.
- Review 1220-0736 F5: E-0172 tie rule 'lower Eq. 8' withdrawn before any selector row (experiments/E-0172/results/lock/amend_tie172.json): tied set is reported and all members scored.
- Running 09:2x: E-0174 p3 (fork174.py AttributeError on EngineI.method; fix and rerun fork stages on the existing 16 DB7 rollouts; Slurm 1, <= 1 GPU-h; qualification only, no pricing until E-0176).
## Queue (last progress)
- [12-19 18:3x] G-91 better than the gradient: K4 and the width law retired; next = idea cycle 1219-1822-G_80-S1.
- [12-19 00:5x] R: G-90 cost models from any field: 6 gated in two rounds, none gave a design (lup1 known); strategy review 3 done (DEC-1219-b); fpt1 known; ops1 known; E-0155 p2 undecided; next from the joint plan.
- [12-18 23:5x] R: G-80/G-81 KV cost model: note kvft1 (Codex) = no test now: no candidate differs from the strongest full K/V rival with a clear margin (E-0151 already has DEFECT key score wrong, gradient right on K4V2 vs K3V3). Blocker: a new account of finite K/V error during long decoding -> an area of the next G-90 batch.
- [12-17 09:5x] 72 MB joint loss: interaction term (G-56, P68HG).
- [12-17 07:2x, blocked until a D1 method beats the incumbent on dev] method-contest prereg for D1 (PM-KVQ / KIVI / GGA+PW).
- Closed (no adoption): lambda picks, DP static pick, front ladder, late switch, write-merge, compact GDN state, eviction, length-schedule joint, per-layer K/V mixing, stride-1 costs, head JSD DP (p51, p64, p66), state menu {2,3,4}, 2-bit-base measurements (p64-p67).

## Recent
- 12-17 07-13h: p64-p68: head costs from a 2-bit base fail; group JSD joint plan ties; bf16 floor found.

## Facts moved from Now (12-18 21:5x)
- JSD is not the plan score (G-87); its sign against accuracy depends on the harness (E-0153 p1). E-0152: any early change redraws downstream errors.
- Portfolio: last first tests: E-0144 OP-Eq8 (state, retired C-0172), E-0146 (state, retired C-0177), E-0147 (state, closed C-0176); KV: none since E-0137. Facts: fp32 vs 7 MB state +29.9 pt (E-0142); one width exchange moves outputs (TV 0.06) not quality (+-0.0005, E-0147); K3 KV makes state errors ~100x first-order (E-0145).
