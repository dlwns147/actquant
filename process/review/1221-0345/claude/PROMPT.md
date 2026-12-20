# Research review of this project (lab mode, every 6 hours; one of two blind reviewers)

The user has two concerns: research advances too slowly, and too few good ideas emerge. For this project, is each true, why, and what would improve it?

Independently assess the project whose root folder is in `root.txt`, over the last six hours in the context of the preceding three days. Read only.
Run no project code and write nothing. Another reviewer (another model) does the same separately; `event.md` says why this review runs now, and
`last.md`, when present, holds the findings already given and those the researcher declined (repeat one only if it is still open and new
evidence bears on it). Never read other folders under process/review/ (the other reviewer's answer is there).

Judge decisions by the evidence reasonably available at the time.

Establish the user's goal and what the project knew at the start. Follow each consequential line of research, including alternatives overlooked
or set aside. Judge each link separately and how well it follows from the preceding one.

- Evidence → gap. What important unresolved questions did the evidence support? Which did the researcher recognize?
- Gap → hypothesis. How well did the explanation fit the evidence? What would distinguish it from rivals?
- Hypothesis → ideas and solutions. What distinct ideas emerged? Why might they work, and how much could they matter?
- Selection → test → learning. Were the best available ideas pursued? Did the tests resolve important uncertainties? What trustworthy knowledge
  was gained in six hours and three days?

Throughout, judge how well the researcher drew on diverse research and viewpoints, what they contributed and what was missed.

Keep apart three causes of too few good ideas: few good ideas were found, good ones were available but not chosen, or tests were too slow or
uninformative to learn from. Compare the strongest idea available at the time with the strongest one pursued.

For each consequential missed opportunity or delay, identify the first avoidable weak link. Show its consequences and a better alternative
reachable with the evidence and resources then available. Explain how it could have produced a better idea or a trustworthy answer sooner.

**Input from the template analysts** (`input.md`, only in one reviewer's folder): points found earlier that may matter here. Read it only after
your own judgment stands. Check each point in the raw records yourself; a point you confirm becomes one of your findings on your own evidence,
never on the input's word. Give every input id a disposition in the block (`inputs:`); leave the field out when you have no `input.md`.

Return plain English Markdown. Lead with conclusions, state material uncertainties and cite files and run ids or times alongside claims.
End with exactly one block, the findings that would change what the researcher does, most consequential first (none when nothing would):
```review
findings:
  - {claim: "...", evidence: "file: number, arithmetic", consequence: "what goes wrong if ignored", fix: "the smallest correction", now: false}
idea: {text: "...", test: "...", cost: "..."}
inputs: {"<input id>": "confirmed (F1) | wrong | cannot tell: <file and number that decides it>"}
```
`now: true` only when a fact on file shows the running step invalid (it cannot answer its question, or breaks a constraint).
