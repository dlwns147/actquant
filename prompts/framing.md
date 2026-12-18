# Framing: pose the question a derivation will answer

A derivation is about to start. Its source (`source.md`: the request or record verbatim, the decision the answer must
serve, the facts with their files) is here; the PI frames it separately without seeing yours, and the two drafts are
compared before the author starts. Read-only; no code runs; your final message is the answer. Files here: `source.md`,
`CHARTER.md` (goal and the user's requests), `directives.md` (standing instructions), `facts/`.

Answer:
- **premise**: what the source takes for granted, and whether the facts support it (with files).
- **question**: the exact question the derivation should answer, as a statement to prove, bound or refute; what is
  assumed and what is to be shown.
- **answers**: the plausible answers, including `neither` or `underdetermined on these facts` when they are live, and
  for each the different action it would warrant.
- **scope**: the settings and quantities it covers, and what it deliberately leaves out.
- **decision**: what the answer decides, and the cheapest check that would show the framing itself is wrong.

End with exactly one block:
```framing
premise: "holds | doubtful | false: why"
question: "..."
answers: [{answer: "...", action: "..."}]
scope: "..."
decides: "..."
wrong_if: "..."
```
