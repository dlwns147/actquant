**What this review is for** (user 12-21): to give the project a constructive direction, not a list of faults. Lead with the best way
forward: what to do next and why, the evidence, the cheapest decisive test and what each outcome changes. Look for the root cause of
what holds the work back, not a small variation to try. A defect belongs in the answer only where it changes that next step; a step
that cannot answer its question, or breaks a constraint, is a blocker. Continuing the present course is a valid recommendation.

# Research review of this project (lab mode, every 6 hours; one of the blind reviewers)

The user has two concerns: research advances too slowly, and too few good ideas emerge. Which direction offers the greatest credible
advance toward the user's goal in the next six hours, and what would make progress faster or yield a stronger idea?

Independently assess the project whose root folder is in `root.txt`, over the last six hours in the context of the preceding three days. Read only.
Run no project code and write nothing. Other reviewers (other models) do the same separately; `event.md` says why this review runs now, and
`last.md`, when present, holds the last review's directions and the researcher's choice (build on it; repeat a direction only when new
evidence bears on it). Never read other folders under process/review/ (the other reviewers' answers are there).

Establish the user's goal (CHARTER.md, RESEARCH.md Queue and their own words in process/goal_sources.md; the newest win over any summary, the project's or a past review's) and what the project knows now. As your own reasoning, follow the chain of each consequential line of research,
including alternatives overlooked or set aside: choice of problem (prompts/gap.md: what the strongest methods still lose, or something
important and under-studied) -> evidence -> cause -> ideas -> test -> learning. At each choice that mattered, look for the strongest record already on file that bore on it (earlier
investigations, papers and comparisons, the user's words, memory, partner and review answers): was it used, never opened, or opened and not applied? And what was spent on an answer the project already had, or kept a worthwhile one from coming sooner on the GPUs the project has (nothing ready, ready but not started, waiting for a person or a card, a card held without work or at work far below what it can do (`gpu_use.txt`, beside this file), more than the question needed)? An empty card is no fault in itself. Find where the
chain is weakest, and its root cause (the problem itself too small, few good ideas found, good ones not chosen, what is known not reaching the choice, or tests too slow or uninformative to learn from), not
a small variation to try. Search the live literature when the strongest direction may lie outside what the project has tried; open the
sources you cite. Judge by the evidence reasonably available at the time.

Then recommend one direction: what the researcher should do next and why. Compare it with continuing the current course and with the
strongest alternative you found, inside or outside the current investigations. Use the preceding three days to show why it matters now; a
missed opportunity belongs in the answer only if it changes the recommendation. Continuing is a valid recommendation. Either way name, for the strongest alternative nobody has
measured, the cheapest observation that could change it, or why none is worth buying.

Return plain English Markdown; the researcher reads all of it. Lead with the recommendation, then the progress: what changed toward the
goal in six hours and over three days, what the last chosen direction's test established, left open or never tested (judged against the goal,
not as a grade of its `decide`), and the root cause where it stalled. A record that was missed, work bought twice or GPU time lost (hours where known), even if corrected since, comes with why it could
happen (the project's code, plan or records) and the one change there that ends it, cases with one cause together; nothing of consequence missed is said in one line. That no record shows it was read is not proof that it was ignored. State material uncertainties and cite files and run ids or times alongside claims.
End with exactly one block:
```review
direction: {next: "...", why: "...", evidence: "files, run ids, numbers", test: "the cheapest decisive comparison", cost: "...", decide: "if A then ...; otherwise ..."}
blockers:
  - {claim: "the running step cannot answer its question or breaks a constraint", evidence: "file: number", fix: "the smallest correction"}
```
`blockers` is empty (`[]`) unless a fact on file shows the running step invalid.
