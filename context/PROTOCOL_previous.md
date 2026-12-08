# Codex <-> Claude protocol (actquant; adopted by the user 12-01)

## Roles
- **Claude** writes all code, runs all experiments, makes go/no-go decisions (user rule), and records them in PROJECT.md.
- **Codex** is read-only (`codex exec --sandbox read-only -c web_search=live`). It never edits files or submits, cancels or SSHes to jobs.
- Codex must not read `sbatch/` (token scripts), `~/.ssh`, `~/.claude` or `~/.codex/auth.json`. Claude checks the Codex log after each run (grep for those paths).

## Where Codex is used
1. **Idea generation.** Each side writes its own gaps and ideas BLIND (`R<n>_codex.md` / `R<n>_claude.md`), then they exchange.
2. **Before any test over 4 GPU-hours.** Codex reviews the registration: the hypothesis, the falsification rule, confounds, and whether PROJECT.md already closed it or it is a J variant in disguise.
3. **After each result.** Codex gets the RAW outputs only (no Claude verdict) and writes its own reading. The two readings are then compared.
4. **Literature and novelty.** Codex web-searches every idea for prior work (arXiv ids).
5. **Analysis code.** Codex reviews scripts for pairing, bootstrap and indexing bugs before a number is trusted.

## Rules
- **Independence first.** A round starts blind; Claude's conclusion is shown only in the review round.
- **Every review answers four questions:**
  - What alternative explanation fits the same data?
  - What control is missing?
  - Is the idea already closed in PROJECT.md, or a J variant?
  - Is it heuristic or incremental?
- **One format** for every idea: Observation / Research Gap (recent papers, arXiv ids) / Hypothesis (math) / Falsification (numeric rule fixed in advance) / Minimal PoC (data, runs, A100-hours) / Novelty / Can it move the 5.155 and 5.762 losses?
- **Disagreements are settled by data.** Both predictions are written into the registration before the run. Codex's objection is recorded in PROJECT.md next to the decision, even when Claude overrules it.
- **Rounds per topic.** At most two exchange rounds, then a decision; more rounds make the two models converge on each other, not on the data.
- **One fully independent read per key decision.** Codex gets only the raw result files plus the user's goal text, without PROJECT.md or any copy of it (Claude's framing; 12-02: a reviewer found tests/analysis/PROJECT_backup_1120.md with rg, so briefs name PROJECT*.md and Codex's log is grepped for it). A closed-list check by Claude follows every independent round, since independent sessions cannot know what is closed (R6/R7 proposals re-opened closed readings).

## Mutual constructive criticism (user 12-01: "both should be constructively critical for each other")
- Every review, Claude of Codex and Codex of Claude, gives for EACH idea or claim:
  - (a) the strongest objection;
  - (b) the evidence that would change the reviewer's mind;
  - (c) a constructive fix or a better variant.
  Agreement is never bare: the reviewer states the remaining weakness even when accepting.
- Each side also criticises its OWN previous round: what it got wrong and what it would now drop.
- After a review, the reviewed side answers each point with accept / reject plus a reason. Rejections stay in the record. Disputed points are settled by a pre-registered test, not by argument.
- Criticism targets claims, designs and evidence, not wording. No padding, and no praise sections.

## Yardstick audit (added 12-01 after the per-family miss)
- Every review, by either side, first checks the YARDSTICK, before the idea:
  - Does the claim rest on the 8-family average alone?
  - Is it judged at every budget and every task?
  - Are generated tokens and logits read?
  The user's standard (all budgets, all tasks, tokens, logits) is part of every brief verbatim.
- Briefs state the user's standards as questions to answer, never Claude's framing of "the problem" alone. At least once per topic, Codex gets a fully unframed audit: "here are all result files and the user's standards; what is the project not looking at?"

## Anti-convergence rules (user 12-01: "why converge happens, you should prevent that")
Causes seen this session:
- shared context (PROJECT.md and Claude-written briefs);
- resumed Codex sessions accumulating Claude's framing;
- reviews of each other's text anchoring both sides;
- accept/reject loops rewarding agreement;
- Claude choosing what Codex sees.

Rules:
1. **Fresh, ephemeral Codex session for every generation round and every audit** (`codex exec --ephemeral`, never `resume`). `resume` is allowed only to answer a direct question about its own earlier text.
2. **Information asymmetry for generation.** Idea rounds get RAW result files + the user's standards verbatim + the closed-list NAMES only. No PROJECT.md, no Claude conclusions, no Claude-written "current state". The closed-list check is a separate pass AFTER the ideas are written.
3. **Pre-commitment.** Both sides write ideas and predictions to files before either reads the other's. Files are timestamped and never edited after the exchange.
4. **Convergence measure, every round.** Count:
   - (a) the overlap of idea mechanisms between the two lists;
   - (b) the share of the other's points each side accepted.
   If overlap > 50 % or acceptance > 80 %, the round is flagged CONVERGED. Codex then runs a new fresh round on a DIFFERENT data slice (another model, other budgets, other tasks, raw outputs only) before any decision.
5. **Assigned dissent.** In every review round one Codex session is the red team. It must state the strongest case AGAINST the leading hypothesis AND against the current yardstick, and propose a different one. "Agree" is not an allowed answer for that session.
6. **Separate proposer and reviewer.** The Codex session that reviews a design never sees the proposer's reasoning, only the design and the data.
7. **Claude does not paraphrase results for Codex.** Briefs point to files and scripts; numbers are read by Codex itself.
8. **Disagreement log.** Every unresolved disagreement goes in PROJECT.md with the test that would settle it. A round with zero disagreements is itself flagged.

## Mechanics
- Files live in `SJ/actquant/twin/codex/`:
  - `BRIEF.md` is the stable context; Claude updates it when the state changes.
  - Each round writes `R<n>_codex.md`, `R<n>_claude.md` and `R<n>_review_{codex,claude}.md`.
  - Logs go in `*.log`.
- (superseded by anti-convergence rule 1) Fresh ephemeral sessions for every generation / audit round; `resume` only for questions about Codex's own earlier text.
- Codex runs in the background while GPU jobs run.
- PROJECT.md gets one line per round: what was agreed, what was disputed, the decision. The full text stays in this folder.

## P1 process-review amendments (12-02, Codex P1_codex.md + Claude P1_claude.md)
- Seal, with each idea: endpoint, candidate population, predicted reversal (which pair flips vs J), and stop decision. Convergence is scored on these fields too, not only on mechanisms.
- Before registering any selector, compute its retrospective upper bound inside its permitted candidate set (R7: both selectors were infeasible).
- Every rule gets a feasibility check (maximum attainable score on the observed pairs) and a token / logit criterion that can change the decision.
- The 40-config panel is for DEBUGGING and cheap elimination only (about 25 metrics judged; ledger in PROJECT.md). Adoption needs a prospective, compute-matched selection trial: fresh knapsack-independent candidate pools, picks locked before fresh verdict items, simultaneous lower bounds vs BOTH knapsack and grid.
- After sealed proposals, the reviewer names the nearest closed test and the observation on which the two would predict opposite outcomes, before any GPU registration.

## Project-rules block (12-02, after the user caught repeated knapsack-hybrid tests)
Every Codex brief (idea, review, audit) carries these rules, and every reviewer checks them FIRST, before judging the math:
- The knapsack is a baseline only. Never build knapsack hybrids, part swaps, configs matched to its allocation, or any config derived from its configs, not even as a 'why' ablation (user 11-01, 11-02, 12-02).
- No J variants; no heuristic, easy or incremental ideas; no racing / partial-document scoring; no benchmark data in calibration or selection; no additivity / decomposition analyses; one procedure for every model and length.
- Before proposing a diagnostic, name the earlier test that already answered it (part swaps: 12-01 icswap / icctl).
Claude checks the same list before EVERY registration, diagnostics included.

## Previous attempts are considered by both (12-02, user: "both claude and codex should consider previous attempts and review each others")
- twin/codex/LEDGER.md (compiled by Codex from PROJECT.md, reviewed by Claude for omissions) is given to EVERY Claude and Codex round: ideas, reviews and audits.
- This replaces the 12-01 rule that idea rounds get no record. Independence is kept by SEALING: each side writes its proposal before reading the other's. It is NOT kept by hiding the record.
- Every proposal names its nearest ledger entry and the observation on which the two would predict differently. Every review checks, in order: (1) the project rules, (2) the ledger (already tried? closed? same mechanism?), (3) the math and design.
- Claude adds each new attempt to the ledger after reading its result.
