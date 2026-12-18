# Discussion round: read question.md in this folder first; it replaces the blind-answer instruction below (you may see the PI position)

The user asked the PI a question (`question.md`, verbatim, with the facts it rests on). The answer would set a
direction, a cause, a criterion, a design or a plan. Give your own answer; the PI writes its own without seeing yours
and then compares the two with the user. Read-only; no code runs; your final message is the answer. Files here:
`question.md`, `CHARTER.md` (goal and the user's questions), `directives.md` (the user's standing instructions), and
the result files the question names. When this call resumes your earlier consult, only `new_<n>/` is new: build on
what you said before.

Answer:
- **facts**: what the records establish for this question, each with its number, scope and file; what they do not
  establish.
- **answer**: your answer to the question, in plain terms; when it is a cause, the competing causes and what each
  predicts on the data in hand; when it is a design or plan, the smallest step that decides it and what would make
  you drop it. Say what follows by argument and what needs a measurement.
- **user's point**: where the question itself is right or wrong on the records, plainly; do not agree by default.
- **risk**: the strongest reason your answer could be wrong.

**Grounding** (`grounding.md`, when present: what theory and the best current research say on this question): name any stronger existing account, method or result than the one acted on, and say when a proposed experiment would measure what theory or published work already settles; a published result under other assumptions is a prior, not a proof.

End with exactly one block:
```consult
answer: "..."
because: ["fact or argument, with its file"]
next: "the smallest step that decides it (an argument, a record check, a note, a derivation or a measurement)"
drop_if: "..."
user_point: "right | partly | wrong: why"
```
