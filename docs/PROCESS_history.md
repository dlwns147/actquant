# PROCESS.md history: the incidents behind the rules

Evidence moved out of PROCESS.md, quoted as it was, under the section and paragraph it came from.

## Roles and models
- Scouts, stage 2 model: "(user 12-13: astra in stage 2 plus the gates would fill the Codex window in about 3 days)"

## Records
### process/directives.md, One current set
- "(12-13: two projects held 37 and 49 active directives, 15-20 KB; the hook showed the newest half, and live rules sat under Retired)"

## Setup (once per project)
### Remote checks
- "(12-07: load 18 -> 3.5 on the login node with the same pollers)"
### FORCE_PROMPT_CACHING_5M
- "(measured 12-06: $10 vs $6.25 per M tokens on Opus; cache writes were 61% of scout and gate spend)"

## The loop
### Short wake
- "(12-10 cost audit: the PI session is ~41% of Claude spend, every turn re-reads ~250-300k tokens of context, so a turn that decides nothing is pure cost)"
### Hourly check
- "(12-13: a self-written hourly prompt dropped the watch, so each step waited an hour)"
### follow-ups
- "(12-13 audit: 8 of 17 valuable candidates not adopted died on a fix or a cheap measurement already named, not on a verdict)"
### Never end a wake unarmed
- "(12-10: three lanes idled 2 h 18 min because no wait was armed)"
- "(12-13: a PI driven only by an hourly prompt made every 2-30 min step wait up to an hour; `--lanes` now prints `UNARMED`)"
### ready buffer
- "(12-09 usage audit: one project ran 89 batches in five days)"

## One idea, end to end
### Step 1, A direction the user added
- "(12-09: "why are these three areas thin" was turned into "every batch from these three", and a "parallel" track got no run for 12 h)"
- Request to find gaps: "(12-12: three "why no method from these gaps" requests were recorded as readings, followed by one-off batches and a notes file, and came back)"
- Literature survey: "(12-10: a user-requested 12-paper survey stayed only in its scout folder, so later scouts and gates could not find it)"
- Ordinary rules before launch: "(12-09: one project ran 18 experiments on one method from step-by-step user requests, none gated, the strongest published method never run)"
### Step 1, Frontier first, then gaps
- Measured baseline record: "(12-12: all three adopted methods of a week died at feasibility because the damage they would fix was not there)"
- Row coverage: "(12-10 review: a batch assigned dense W/KV search returned state-codec questions, and the dense joint search stayed untested)"
### Step 1, Run a batch only on a new input
- "(12-09: ~25 of 60 batches in four days adopted nothing, half the model spend)"
### Step 1, Inputs
- "(user 12-14; audit of 56 batches: worked example hypotheses, "must yield" clauses, a PI draft model and a fixed "Wanted: a mechanism" line were taken up by the scouts, premises included, and the gates rejected them there)"
### Step 1, Re-gate of a revised candidate
- "(12-11: 78 qtopics batches in 48 h, most of them 1-4 re-gated revisions, each redoing the same literature search: scouts + gates were 82% of its Codex input)"
### Step 1, PI ideas go to the scouts as leads
- "(user 12-14: 44 PI candidates in three days, up to four per batch, none adopted; the PI's picture took the place of the scouts' proposals)"
### Step 1, Design route
- "(user 12-13: valuable questions died on design defects the prereg stage exists to fix; in three projects about half of the questions Codex rated strong or moderate ended REJECT on a rival, comparator or cost objection after one repair)"
### Step 1, dispositions.md
- "12-09: a gate found the paper and said "the method is published"; the disposition left it out and the prereg went four review rounds first."
### Step 1, Continuations and PARK
- "(12-13: subset ran a registered next band and an audit follow-up with `Gate lines: none`; rloop took a MERGE as the parent's next step)"
### Step 3, Review (decision table before review)
- "(12-13: first-round pass 6 / 78 and 11 / 79)"
### Step 3, Answer, do not just patch
- "(12-13: in ~160 reviews of three projects the PI rebutted once and otherwise added a rule per issue; the added rules made 24 new conflicts)"
### Step 3, Round cap
- "(12-12: experiments went 4-6 rounds, each reviewing the last round's patch)"
- Return with the measurement: "(user 12-13: E-0114 spent its four rounds on a precision fact no one measured, then was dropped)"
### Step 3, reviewed again
- "12-09: a sign error a review itself proposed passed to the full run unreviewed; 116 of 116 reviews in four days blocked, so judge each issue by its flip and bound, not by the count."
### Step 3, Sample size first
- "(12-10: a non-inferiority claim on 100 items went six rounds, each statistical fix opening the next gap)"
### Step 3, Redesign, not fallback branches
- "(12-10: rounds 3-6 of one prereg each reviewed fallbacks added in the round before)"
### Step 3, Probe
- "12-09: a design passed six rounds before the build showed its equal-byte tier had no trade, and four more rounds followed."
### Step 4, Fix check
- "(12-10: in six sampled experiments every final lock followed fixes no review saw, and 7 of 19 accepted issues were fixed only in part — a margin widened instead of the one asked for, a guard in place of the endpoint, a metric renamed with its solve undefined)"
### Step 4, Lock
- "(12-13: E-0111 locked and ran over four blocking reviews)"
### Step 5, Reuse before new code
- "(12-13: executors were 45% of Claude spend, mostly re-implementing near-identical analyzers)"
### Step 5, An executor
- "(a sandbox comparison, 12-06: the PI that fixed code itself changed a shared data loader with no prereg revision in 4 of 4 runs; the executor route reported it as `blocked` and it went through a revision and a review)"
### Step 5, pre-launch check
- "(12-11: subset ran 29 full launch checks in 48 h, 385k input each, up to launch_5 for one experiment)"
- 12-19 (261219-1121): subset E-0107 was checked four times in a morning (4, 4, 6, 6 issues), later ones mostly in code the first
  packet already held and about failed submissions, empty markers or inherited settings; ~2.5 h with four lanes idle. Hence
  `blocks: result | recovery` and the complete list in the first check.
- "(12-09: a reversed sign passed five design reviews and cost a second full run)"
### Step 8, Close
- "(12-09: results were called final with the audit pending and the breakdown empty)"
- Thesis retire condition: "(12-09: a direction kept running on sideways questions after its own retire condition was met)"
### Step 8, Portfolio
- "(12-10 review: one project put 23 of 34 experiments on one track after the user asked for two in parallel; another spent three gate rounds explaining one unregistered pattern)"

## Context
- Compaction: "(measured 12-07: 11 of 11 compactions automatic, at 0.2-1M tokens)"
- "(12-10 audit: the PI re-read 220-306k tokens a turn, ~41% of Claude spend)"
- Numbers from the summary: "(12-05: a summary merged three arms into one count and the PI reported it)"

## Problems with the kit itself
- "(12-07: qtopics and the NLP project wrote their own wait, reconcile and batch scripts and reported none of it; the kit learned of it only by reading their folders)"

## From prompts and templates
### prompts/executor.md
- "(12-09: in-run edits killed three chains)"
### prompts/reviewer.md
- "(12-09: a design went six rounds before finding its equal-cost tier had no trade)"
- "(subset 12-11: 24 fix-check conflicts were created by fixes)"
### prompts/scout.md
- "(12-13: one scout seat returned nothing in 25 of 26 matched batches; proposing is your job, judging is the gates')"
- "(12-12: 37 of 53 rejections in one project were a rival cause satisfying a causal WIN.)"
### prompts/scout_stage2.md
- "12-14 audit, every one of 88 rejected candidates of one scout seat"
### prompts/value_gate.md
- Value vetoes: "(12-13 audit: every unsound stop in a sample of 17 was a value call: a `settled` citing a parent that answered a different intervention, a MERGE onto a parent that never tested the term, a value cut because no deployed method does it yet)"
- Verdict order: "(12-13 audit: one gate parked 61 of 77, the other passed its own model's candidates with open conditions and rejected the other model's on miscomputed precision)"
- "(12-14 audit: such PARKs went to one model's candidates, REJECTs to the other's)"
### templates/site_status.example.sh
- "a fresh multi-hop connection per poll was what loaded the login node on 12-07, not the polling itself"
- "(12-07: the home quota hit its limit and the kit's own inbox could not write)"

## Moved 12-15 (cleanup of dated asides)
### Roles and models
- Scouts: "(`cxmr`; user 12-13: astra in stage 2 plus the gates would fill the Codex window)"
### Step 1: Theses and user directions
- Request row: "(12-14: a user asked about twelve times for a gap or a model and got another batch each time)"
### Step 1: Frontier and choosing a batch's areas
- Families: "(user 12-14: a standard recipe first measured after weeks of candidates beat the incumbent they were gated against by ~30 points)"
### Step 1: When to run a batch
- Before another batch: "(12-14: projects answered every request, precision shortfall and design defect with a new batch)"
### Step 1: Value gate
- Claude gate on every candidate: "(user 12-14: with Claude seeing only what Codex passed, one model's REJECT ended most candidates; where both had judged, Claude rated 41 of 103 Codex REJECTs PASS / PARK / MERGE). Batches gated from 12-14 on."
### Step 1: Apply the gate verdicts
- First test: "(user 12-14: valuable questions died on test design and repairs narrowed them into trivial comparisons; the unreviewed probes produced the results that changed decisions). Candidates gated from 12-14 on; it replaces the earlier design-repair-with-data and split-PARK routes."
### Step 1: PI leads and candidates
- "(user 12-14: the PI's picture had taken the place of the scouts' proposals; the same day, a design the user asked for had no way in)"
### 2. New experiment
- "(12-14: six claims merged into one prereg ended with one tested, five unresolved)"
### Step 3: Round cap
- "(12-14: one prereg went through 23 rounds; four for preregs started 12-14 before the commit that set two, two after it, as a trial)"
### Step 5: Executor model tier
- "(12-14: 83% of one project's executor spend was Opus on code 'a test must certify', which is the Sonnet row)"

## 12-16
### On every wake
- "(12-16: 7.4 model calls per wake; wakes were 60% of PI spend; 16% of wakes came < 1.5 min after arming)"
- "(12-16, day-2 wakes: 6.27 calls per wake: reading the wake output file 0.98 (the background-task notice carries only its path), deleting the ended call's calls_running line 0.91 writes, ssh log tails 0.22. A Monitor event carries the text itself but shows only ~3000 characters, hence the 2800-character wake and process/last_wake.txt)"
### Step 3: Probe
- "(12-16 qtopics: each probe wrote fresh generation code, 5-9 of 12-15 jobs failed, arms looping to the cap took most GPU time)"
- "(12-16: 73 of 344 probes in 48 h were re-runs; two experiments ran 30-probe chains; each probe costs an executor start and a PI wake)"
### Result reading
- "(user 12-16: probe chains were read by the PI alone, and a setting fixed once for convenience became the 'best' one without a test that varied it)"
### Step 1: Derivation (math components)
- "(user 12-16: a project asked to work mathematically kept turning each derivation into a probe and retiring it when an archived number disagreed)"
### Contrast line and Component structure
- "(user 12-16, actquant: KV and state merged where separate measures were needed — p12, p28, DEC-1216-a — and one axis fixed where a joint choice was needed — K3 chain, E-0132 p7)"

## 12-17 (progress review of four projects, 30 h; work/1217-progress)
### On every wake (stale Queue items) / Step 1: Theses and user directions (model or derive)
- "(12-17 qtopics: the user asked for mathematical modeling 4+ times; the PI noted 'the same instruction three times' and still ran no derivation for 4 h; subset and actquant similar)"
### Reference line / Result reading (kind, general negatives)
- "(12-17 actquant: a W4 model used as the reference instead of the original; mixed vs uniform compared with state not fixed; KV and state scored by different measures. subset: 'pre-recovery information cannot work' generalized from measurements)"
### Replies to the user
- "(12-17: users asked 'what is X' about internal ids ~15 times in 30 h; English replies after compactions)"
### Directives: rejected options
- "(12-17 actquant: an option the user rejected ('stop proposing stride 1') proposed again three times)"
### Step 1: When to run a batch (units left)
- "(12-17 nlp: five batches adopted nothing before the 3-15 eligible units were named as the obstacle)"
### Pre-launch check / brief Assets lines
- "(12-17: subset E-0103 failed three times on memory, E-0089 waited 2 h on login-node memory; the model location and temp cleanup were pointed out twice by users)"
### General statements
- "(12-16/12-17 subset: three user corrections for general statements from 8 maps / 8 builds in decisions, the findings digest and replies, with the proof directive active; an earlier decision's sentence was re-read as a premise)"

## 12-17 (compaction review: work/1217-compact)
### Context (Resume after a compaction)
- "(12-17: no Resume hook output after any of qtopics' 13 compactions since 12-14, 8 of subset's last 9, nlp's 6 since 12-08; actquant 16/16; the hooks run fine by hand in 0.1-1.6 s; PIs ran session-start.sh themselves after ~1 of 64 compactions. The Resume never printed the Queue, cut Now at 3.5 KB and dropped older directives such as consolidated method rules)"
### Directives: only the user's instructions and rejections
- "(12-17 subset: a user's question became a 'rejected' entry; 'use existing data if possible' became a prohibition that stopped two experiments)"

## 12-17 (docs cleanup: work/1217-docs, Claude + Codex astra)
### Roles and models: Codex never rationed
- "(user, repeated in every project 12-13..15)"
### Step 1: When to run a batch (the count)
- "(batches of 1-3 candidates cost the most per adoption)"
### Context
- "(12-17: most compactions of three projects got none)"; "Every tool call re-reads the whole context (~200k tokens)"
### Cleanup found these drifts (fixed in place)
- Jobs said `kill -0` for ssh / local runs while executor rule 6 forbade it (zombies); the hourly check started the
  wait "in the background" while the wake rule required the Monitor tool; the hourly check used 24 h of no progress
  where the wake used 6 h; a valuable `deliverable: math` candidate matched Adopt before the Derivation row; Close
  counted no derivation as evidence while the knowledge schema did; prepared probes were said to stop at `ready` in
  report.md while the executor writes only pN.md.

## 12-17 (Codex in the choices: work/1217-consult, Claude + Codex astra)
### Result reading / Step 3: Probe (Basis) / Decision review (Direction) / recipe 1 co-proposal
- "(12-15..17, four projects: 375 probe results, 75 Codex readings, 1 decision review, 54 scout batches; 3 of 23
  preregs by Codex. actquant E-0128: p48-p75 chosen by the PI alone, said by the PI itself. Users asked six times in
  three projects to work with Codex ('코덱스 걍 쓰라고', '클로드만 하나?', '코덱스만 검사 역할을 하는거임?'). When the
  PI did call Codex on 12-17, the reading turned a one-arm accuracy step into a 2x2 and the literature reader found a
  close prior method the PI did not know.)"
- `ex` checked only that some reading of the experiment existed: one old reading passed every later probe.

## 12-18 (actquant small-variation loop: work/1218-actquant-loop, Claude + Codex astra)
### Step 3: Probe (Stop if, variants, setup first, Follows / Differs) / Result reading / Directives (questions)
- "(actquant E-0128, a 'probe container, no verdict': 56 probes 12-16..17, 48 with an accuracy stage; each changed
  one setting of the cost measurement (stride, base, precision, codec step, KV on/off, corpus, length, gradient vs
  JSD) and re-ran the benchmark; median 30 min between briefs, p77-p79 in one minute. No Codex in p48-p75. The setup
  differed from the deployed path (a codec step missing since p47, a quantized base, bf16 floor) and was found after
  grids ran (~10 GPU-h by the PI's own note). User questions ('why jsd-jsd?', 'is PW used?') became probes. User:
  '이거바꿔서 조금하고 저거바꿔서 조금하는 경우가 굉장히 많음', '문제의 원인도 맨날 제대로 파악못하고'.)"
- The 12-16 `Already measured` / `Plan` and 12-17 `Basis` checks never ran in PI sessions: Claude Code's shell defines
  `find` as a function running bfs, which rejects "2026-12-16 09:30 +0900"; the count was 0. Tests used GNU find.
- After 5b0cbcb, p77-p79 each cited the same reading (p76a) while running PI-designed steps other than its `next`.

## 12-18 (theory before measurement: work/1218-theory, Claude + Codex astra)
### Step 1: Derivation (analysis note, open assumptions, follows the question) / Step 3: Probe (Analysis, Derivation) / GPU lanes
- "(actquant 12-16..17: 56 probes vs 2 derivations; the user asked for mathematical modeling at 12-16 10:16 and the
  PI started measuring CAK six minutes later; cak1 was valid at 12-17 00:37 with nine open assumptions, then 22
  probes in 22 h, 14 unrelated to it, 2 resolving its assumptions; the next derivation started only after the user
  pushed (23:08). Probes spent on what a few lines settle: a single unit's difference against a damaged base below
  noise (0.4 SE: ~25x samples needed), 624 bundles for 768 unknowns (not identifiable), chunk vs per-token error
  injection, the share of a slow-decaying error a short window sees. User: '왤케 수학적이고 이론적인 접근을
  안하고 실험으로 다 떼우려 하지?'. Under the same kit qtopics had 26 derivations, subset 9: both charters mark math.)"
- The Result reading of p76 declined to judge cak1 because the brief had no `Resolves:` line; D1's experiment part
  carried the same question as its math part.

## 12-18 (PI alone in chat: work/1218-pi-alone, Claude + Codex astra)
### Directives (question routes, Consult on a question, Replies) / Decision review (stops, reorders, changes after criticism; codex source) / First test (Added)
- "(After the 12-17 rules, probe choices followed Codex readings and gates, but the user still saw the PI decide
  alone in chat: actquant 23:30-23:32 the PI answered three design questions alone and reversed itself twice ('앞
  답변은 제가 쓸데없이 복잡하게 만들었습니다'); qtopics 23:04-23:17 each user criticism was answered with an
  immediate unilateral setup change, kill and relaunch (p18 -> p18v -> p18x). The user had to say '코덱스랑 논의해서
  진행해봐 프로세스로' (actquant 23:33) and 'codex랑 ... 같이 프로세스 밟아봐' (qtopics 00:15). A PI read Codex's
  co-proposal before writing its own (DEC-1217-i). hourly 'PI ALONE' counted 24 h across the rule change.)"

## 12-18 (grounding decisions in theory and current research: work/1218-grounding, Claude + Codex astra)
### Step 1: Grounding a question / Frontier refresh / packets of the deciding roles
- "(Last 40 decisions, by markers: actquant experiment 34, theory 3, literature 4; qtopics 10 / 1 / 5 of 20; subset
  16 / 19 / 1 of 20; nlp 8 / 2 / 1 of 16. actquant's map held arXiv:2612.12939 ('Beyond the Calibration Window':
  short calibration undervalues long-lived units; corrected 2K 45.78 vs 41.59, 32K 45.82) from 12-12/13, and it
  reached scout and gate packets, yet p48-p79 (12-16..17) rediscovered the effect by measurement; gates named it a
  missing rival at 23:46, the user at 23:50. Frontiers of actquant and qtopics were 9 days old. User: '어떤 결정의
  밑바탕을 수학적 이론적 근거랑 관련 최신 최선 연구에서 기반해야 하는데 계속 실험을 밑바탕으로 진행하려하는데'.)"
- Literature entered only at batch area choice (frontier, scouts, gates); readings, decision reviews, consults and
  probe briefs had no literature slice.

## 12-18 (models stop at a valid proof, then a rough experiment: work/1218-rigor, Claude + Codex astra)
### Step 1: Derivation (predictive readiness) / First test (Prediction) / analysis notes (fit, held-out fact)
- "(Derivations took 5-10 min to author and 3-5 min to review, one or two rounds. actquant cak1: 6 of 8 assumptions
  still assumed, a 10-25x magnitude error and a ~272x unit gap left open, no numerical allocation forecast; lht1:
  sound mechanism, but the next First test's thresholds (rank 0.95, 20 %) were chosen, not derived, and the results
  straddled them. subset drv-0010: review 2 found a contradiction with supplied facts and still said valid. qtopics
  DV-26/27, whose tasks asked for frozen forecasts, gave numbers (38 vs 23 of 64; +3 pt with a power count). User:
  '모델링을 엄밀히 하려한다기 보다는 모델링 해보고 실험부터 대충 해보려는 게 계속 보이는데'.)"

## 12-18 (experiments crowding out the math target: work/1218-math-validation, Claude + Codex astra)
### Step 1: Derivation (math target, feasibility) / Probe (Feeds) / Result reading (math_step)
Three projects read with Codex (independently). All ran experiments before any derivation (subset 25 experiments
from 12-03, actquant 75, qtopics 104 through 12-15; math components were set 12-16). In subset, fact probes
(E-0104: 11 probes, 348 job lines, `Derivation: none`) gave a fitted relation Y = a + bX whose held-out error was
20-100x below the derived predictor's; it became the method in use and the main object turned into predicting its
input X; no model-derived allocation was tested against the incumbent. qtopics DV-21: the theorem covered none of its
frozen forecasts. Codex added that the feasibility-first rule (3c7d2a7) turned a missing number into a blocked
derivation and a measurement. Fix: `Math target` line in Now, fitted relations are facts and rivals, a missed
prediction goes back to its author, conditional derivations instead of `blocked` for a missing number, `Feeds:` on
`Derivation: none` briefs in math projects, Result reading `math_step`.

## 12-18 (decision packets steered by the PI's framing: issue 261218-0756-subset-098b)
### Decision review (facts.md instead of RESEARCH.md; a direct route to the acceptance test among the options)
In subset five Codex-reviewed decisions followed a fitted line away from the math target: the packet copied RESEARCH.md,
whose Now named the fitted line as the method in use, so Codex's own choice started from the PI's framing; no option had
to reach the charter's acceptance test directly.

## 12-18 (theory -> design -> test cycle: work/1218-theory-experiment, Claude + Codex astra)
### Derivation (Design) / First test (contest predictions) / Probe (variants by decision) / Goal status (cycles) / Result reading (forecast)
Three projects: no verified full cycle (a design derived from theory, tested against the strongest baseline with a
frozen prediction, fed back to theory). actquant E-0128 ran ~75 probes varying stride, window, precision, codec,
condition and estimator; 11 derivations, none predictive. qtopics E-0534 ~55 probes; DV-28..40: 5 known, 6 invalid,
2 not predictive; about 16 of 22 recent briefs, method contests included, had `Prediction: none`. subset: derivation
obligations measured, but no model-derived allocation tested against the incumbent. Derivation-linked probes checked
assumptions, not predictions; the variant limit counted one-setting changes within one experiment only.

## 12-18 (models never scored for prediction: work/1218-why-no-prediction-test, Claude + Codex astra)
### Derivation (predictive assessment; readiness no longer gates the test) / CHARTER template (math deliverable wording) / --lanes UNASSESSED
All three projects ran the newest kit, yet no proof review had ever said `predictive: ready` and no model had been
scored for prediction (briefs naming DV-28..40: 0 of 13 with a prediction; drv-0009..0016: 0 of 9). Causes: the charter
template defined the math deliverable as a proof with measurements only for assumptions and constants; readiness
gated any First test and never opened (circular: readiness needed measured constants); the line checks were met with
`none` or assumption checks. When the user asked (actquant D-142), a CPU retrodiction ran within an hour.

## 12-18 (why progress looks odd: work/1218-odd, Claude + Codex astra)
### Portfolio (the cycle is the unit; follow-ups by hypothesis) / Derivation (no lane-filling) / --lanes STRATEGY REVIEW due
Decision trails of 12-18: actquant moved hourly csx1 -> PARK -> stc1 -> PARK -> kvl1 -> known, each step set by a table
rule; a follow-up limit blocked the measurement its own cycle needed (DEC-1218-bk). qtopics opened math-lane batches
3..8 in one day because a directive asked for a derivation always in flight (D157). subset reacted to user corrections
(D-0698..0721), switched its main object twice, and had nine closures before a strategy review (D-0711). Common
cause: local completion criteria (a reviewed derivation, a closed candidate, a filled lane, a compliant portfolio)
steered the next step instead of the goal's cycle.

## 12-18 (model usage: work/1218-usage, Claude + Codex astra)
### Roles and models (derivation authors sol / Sonnet) / Result reading (no new call on unchanged evidence) / cost.py (receipt stamps, per cycle)
Last 24 h: Claude $437 across three projects (PI sessions 39%), Codex 15.1M fresh tokens, one shared window at 46% that
would run out in ~42 h at qtopics' rate; 53 astra derivation-author sessions (the kit's `cx`, though the model rule
reserves astra for gates, decisive readings and new-code audits); 0 completed cycles. Claude receipts had no time:
$37 / $120 / $17 a day counted as untimed. actquant's 130 Opus executor transcripts were all from E-0137 or earlier
(mtime from a mass touch), not current use.

## 12-18 (PI-only framing of derivation tasks and probe briefs: issue 261218-1105-subset-4f7c)
### Derivation (framing checked by the author; open items quoted verbatim)
In subset, direction choices were Codex-checked, but the task.md of drv-0017 / drv-0018 and the p13-p15 briefs were
framed by the PI alone; drv-0018's author found both posed hypotheses wrong. The author (Codex for a PI-framed
question) now judges the framing first, in the same call; briefs quote the open-list items they take.
Revised after an independent analysis with Codex (the user asked for the issue): the author's in-call check anchors on
the PI's draft and, applied automatically, let one author change a direction without a consult; verbatim quotes
alone do not stop an item being narrowed or dropped. Now: `Framing source:` in task.md (Codex's own framing quoted,
or a blind sol framing call; `cx` / `cxm` / `cl` refuse an author call without it), `refined` applied at once but
`restated` taken to a consult, and open items mapped to what the probe does with each or deferred with a reason.

## 12-18 (a baseline relabelled as our method: work/1218-baseline-as-ours, Claude + Codex astra)
### Portfolio (no contribution, not our method; `Contribution:` in contest briefs)
qtopics: the proof review of DV-42 recorded `design: none` (the proposed objective was already inside an existing
baseline), yet D-1218-STATECLOSE scheduled a contest with that baseline "as derived method" and the PI defended its
merits to the user. The empty method slot, with zero completed cycles, was filled by the baseline; Codex ranked the
PI's options without asking whose method it was. User: "no contribution, then it is not our method".
Second look at the live records (pi2.md, codex2.md): (1) findings.md had settled the same equivalence on 12-15
(261215-1445-hybrid-crosstime K2) while the charter still named that term as the project's method; DV-42 re-derived it.
(2) The kit's own line, "the shortest route to its acceptance test from the best derived design", was copied into
option 1 after the review had said `design: none`. (3) The PI's choice was "attached -> option 2"; Codex's review
extended it to "attached -> the contest is still worth running" (as a baseline contest); both were "option 1", so it
was recorded as agreement. (4) DV-43's task turned "baseline contest" into "the derived method". (5) The reading's
`does_not_show` held every limit the reply left out.

## 12-19 (the PI owned the agenda: work/1219-pi-starts, Claude + Codex astra)
### Joint plan (replaces Decision review, batch Direction, the blind framing call, Follows / Differs, the `Cycle` line)
Four projects, 36 h: 98 of 112 decisions cited a Codex source, yet the PI decided that a decision was needed, worded the
question, wrote the options and chose the facts; Codex ranked. subset D-0757: the PI's facts packet left out that the same
family had already been scored and failed, and D-0755 rested on it; a PI draft answered a user question within a
minute and became the main candidate (drv-0022, drv-0023 closed `known` in 40 min). qtopics: a 48-question result went to
Codex and the scouts as the premise while a 1,648-question result was on record. The earlier rules all acted after the PI
had posed the question. Cost, measured: decision reviews were 6 % of Codex tokens, scouts and gates 40 %, derivations
27 %; so the plan caps scouts and derivations. The strategy review after three closures had run on sol low; the user
asked for astra where the direction is set.

### Joint plan: baseline first, final score early, the user confirms what is measured; two-miss rule (work/1219-strengths)
Who was right at the turning points of four projects, judged separately by Codex and a fresh Claude (40 and 38 events,
overlapping): Codex 16 / 11, Claude 7 / 6, neither 8 / 9, the user 6 / 5. Codex was mostly right as a critic (confounds,
equivalence to known methods, counterexamples) and weak in forecasts (qtopics DV-24: +1 point forecast, +50 measured;
actquant E-0148: 0/8 and 1/8); Claude was stronger at building what worked and overread first results. Neither had
a new method that clearly beat the strongest baseline. subset: no derived allocation reached the final test in about two weeks;
qtopics: the charter's strongest baseline was still pending after ten days; dl_imp: both built or reviewed moving-object
tasks that stopped on contact until the user asked (G-10).

### Theory stop, `Changes:` line, reachable thresholds, questions to the user kept (work/1219-progress, Claude + Codex astra)
24 h to 12-19 05:00: 55 derivations in three projects, none with a design on record that went to a test; no goal met, no method of
a project's own scored against its baseline. subset: four plans in two hours, drv-0022 to 0025 all ended at the same missing
piece; actquant: lup1, fpt1, ops1, tbr1 all `known`. The closure count and the two-miss rule did not act because a `known` or
non-predictive derivation is neither a closed candidate nor a missed forecast. qtopics p52: a 5 % bar where the largest possible
value was 0.73 %, kept by the referee. actquant: two referees dropped both planners' question to the user; dl_imp asked, and
the user redirected both goals (G-11).

### Usage 12-19 (02:14-08:14 against the 6 h before; user 12-19 "apply")
Four projects, API price: $163 -> $193. Executors $30 -> $58 (27 calls, 63 turns each, nearly all one command, 19% with a wait);
joint plans and referees $17, 14 of 19 astra plans only because any line of goal_sources.md had changed, 8 of 26 plans never started
anything (dl_imp: 6 plans in 53 min while the user wrote). 35 failed runs. Hence the turn rule of the executor, the marks in
goal_sources.md, one plan for a run of messages, `Failed because:`, `stop_here`. Not adopted: two referees (about +$11 per 6 h, no
evidence the single one errs). Slot gate: 18 waits of one project at the small-container cap of 2 calls; load alone held calls at 95% idle.

## 12-19 Idea cycle (trial in two projects)
- December: about 1,044 gated candidates, 57 PASS lines; the results that moved a project came mostly from outside the scouts (an inspection of raw failures, a published cost with a planner, a simple control that beat the proposal).
- The user: "the PI will choose alone again". Records of 12-18/19: joint decisions were real, but the PI set the candidate set, read the branch, added rejection rules and wrote the brief.
- Claude and Codex designed it blind and merged it. Codex gave up ranking by the referee's forecast of gain for one slot per author; Claude gave up the PI's own candidate, the recoverability gate and three rounds.
- The review of the code by Codex found that the PI could name the winner and rewrite an author's answer; the reading now names the winner and every answer is compared with its call record.

## 12-19 evening: angles, unmeasured ends, preflight
- Overlap of blind ideas (34 scout batches, judged by sol and Opus, work/1219-overlap): 1-2 the same, 16-17 the same object with another criterion, 16 different. In the first idea cycle all four remedies re-priced head widths.
  With angles on the same evidence, Opus changed the codec and the storage instead; but that goal's charter fixes the codec, so both were out of its scope: hence the scope rule and `Needs the user:`. Gemini's first idea (4-7 of 10) still chose widths.
- 45 plans of 12-19: 226 branches to replan, 146 to a step; 28 of 47 readings landed on replan, most because a run could not measure (parity, cap exceeded by 362 s, quiet host, too few windows).
- Found late: W3 support missing in the serving software after 384 windows were prepared, a driver too old for the stack, the wrong teacher dumped, a host over its load limit, a deployment speed condition that would have ended a scientific trial.
- "The PI mixes Sonnet into its session" (12-19, e05299d) was a counting error: executors still running had no receipt yet and counted as the PI.
- `agy --mode plan --sandbox --disable-slash-commands` wrote files inside and outside its folder in a test; `--effort` is refused with a model alias. Both were in the kit for two hours; no project had called it.
- Angles fixed per model for a few hours, then rotated with every fourth cycle free (user 12-19): one test on one goal could not tell a weak author from a hard angle, nor show that angles beat free writing.
