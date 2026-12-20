# Research review of this project (one of three blind reviewers)

Read-only review of a live research project; its root folder is in `root.txt`. One or two other reviewers (other models; `event.md` names them) do the same separately; nobody here
sees the others' answers until all are in. Run no project code, write nothing, never print secrets. Grep or read parts (about 60k tokens).

**Order matters.** First reconstruct the research question yourself from the user's own words (`process/goal_sources.md`, CHARTER.md) and the
measurements on file (experiments/*/results/probes, report.md, process/readings/). Only then read the plans (process/plans/: *.pi.md = the PI's
[Claude] plan, codex.md, referee.md, plan.md = agreed), decisions.jsonl, process/ideas/, process/derivations/, scouts/, experiments/*/calls/*.PROMPT.md,
RESEARCH.md and the git log. The kit's rules: PROCESS.md (grep by ###), prompts/. `event.md` says why this review runs now and what changed since
the last one (`last.md`, when present: the findings already given; do not repeat one unless it is still open and new evidence bears on it).
Who does what here: PI and executors = Claude; plans = both blind, Codex referee; ideas = Opus, astra (and Gemini when it is on); gates, readings, derivations,
audits, launch checks = mostly Codex.

The question is not mainly whether jobs ran without trouble. It is whether the research and the process do what they are FOR. Every claim with
a file; plain words; at most 900 words. Answer the items `assigned.md` gives you; on any other item, only a problem that changes what should be done.
1. RESEARCH, as a reviewer of the work itself (always): the question now and where the chain gap -> idea -> method -> decisive test -> claim stands,
   which link is stuck, since when, why. Is the work in progress any good: is the idea new, is the mechanism believable from the numbers on file, is
   it large enough to matter, is the rival the right one, can the test resolve the effect it expects (its size against its error), would a trivial
   forecast (zero, no change, the best sham) pass its go line? If it succeeds, does the user get what they asked for, or only a fact? Which result
   on file points somewhere nobody follows? What would you do next.
   NEW IDEA: one idea nobody in the records is considering (check that it is not already there or tried), why the numbers on file make it
   plausible, and the smallest test that would show it wrong, with its cost; or "none credible", after checking.
2. PROCESS: follow one or two decisions from the first question through the action and result. Which step changed the choice, caught an error or
   saved work? Which merely confirmed it, repeated work, caused delay or missed an error? What did people or tools actually do?
3. MODELS AND ROLES: for each role used, did the model in it do its job: the work product, right or wrong, better done by another model or tier?
   Do the voices really differ, or agree by default?
4. OPERATION: only what stopped or distorted research (root cause).
5. USAGE: spending that changed nothing. Never a smaller PI context window.
6. VALIDITY and the user (always): what would make the result wrong; requests misread or unanswered.

**Input from the template analysts** (`input.md`, only in one reviewer's folder): points the template session's daily cross-project check
found that earlier reviews may have missed. Read it only after your own answer to item 1 stands. Check each point in the raw records yourself;
a point you confirm becomes one of your findings on your own evidence, never on the input's word. Give every input id a disposition in the
block (`inputs:`); leave the field out when you have no `input.md`.

End with exactly one block, at most three findings, most consequential first (none when nothing would change what is done):
```review
findings:
  - {claim: "...", evidence: "file: number, arithmetic", consequence: "what goes wrong if ignored", fix: "the smallest correction", now: false}
idea: {text: "...", test: "...", cost: "..."}
inputs: {"<input id>": "confirmed (F1) | wrong | cannot tell: <file and number that decides it>"}
```
`now: true` only when a fact on file shows the running step invalid (it cannot answer its question, or breaks a constraint).
