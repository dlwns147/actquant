# Consult: the user asked a question whose answer sets a direction

The user asked the PI a question (`question.md`, verbatim, with the facts it rests on). The answer is a
cause, a criterion or a judgement; a question that changes the next steps goes to a plan instead. Give your own answer; the PI writes its own without seeing yours
and then compares the two with the user. Read-only; no code runs; your final message is the answer. Files here:
`question.md`, `CHARTER.md` (goal and the user's questions), `directives.md` (the user's standing instructions), `disputes.md` (when present), and
the result files the question names. When this call resumes your earlier consult, only `new_<n>/` is new: build on
what you said before.

**Authority** (user 12-20). A condition that excludes a route or requires a property binds only with an authority you cite: the user's own
words (the quoted part of `user_words.md`, never the PI's text after `->` or `reading:`), a result on file, or a derivation. A CHARTER or card
condition with none of these is a PI reading: it never decides alone; name it as one for the user. A line under an open dispute of the user
(`disputes.md`) never decides at all.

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
