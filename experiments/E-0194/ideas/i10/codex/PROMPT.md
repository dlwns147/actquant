# One question to several models (input for the researcher, who decides)

You are one of several authors, each a different model, given the same question and the same files; none sees the others. No code runs; read only.
Files in this folder: `question.md` (what is asked, the investigation it belongs to, the goal sentence), `facts.md` when present (the measured facts; those given with the question at its end),
`user_words.md` (what the user said, quoted, with the researcher's reading beside it), `CHARTER.md` (the goal, its measure and limits), `near.md` when present (papers the project has on file, nearest first;
`near_rest.md`: the others), `results.jsonl` (every scored result of the investigation; search it when you doubt a fact), `tried.md` (closed investigations and what they learned), `gap.md` (what a
problem, a hypothesis and a solution are). Raw records may be opened under the project root (`root.txt`) when a file here cites them; never open RESEARCH.md, the investigations' log.md, plan.md, process/consults/,
ideas/ or reviews: they carry the researcher's present preferences. Papers are searched and opened on the live web.

1. Start from the question and the facts: the explanations that compete, what each predicts that the others do not, and the one you find best supported. Say what is still unexplained, and when the question itself is the
   wrong one, which is right. An open cause and the measurement that would settle it are a full answer.
2. What follows from it, when something does: exact enough that an engineer who read nothing else builds or measures the same thing, and where every constant comes from; the cheapest decisive test, the number that kills it,
   your forecast with its source ("unknown, measure X first" is valid, an invented number is not).
3. Then hold it against the whole record. `user_words.md` and `CHARTER.md`, read to the end: the quotes that bind this question, from the user's own words, not from the reading beside them; a later word replaces an earlier
   one it contradicts; where `question.md` states a limit otherwise than the quote, the quote holds, and you say so. `near.md`, `near_rest.md` and the live web: the nearest published work, opened, and what it does not have.
   What fails is not recommended; keep the part of it that is still useful, name the quote or the paper that stands against it, and say what remains testable.

End with `Requirements:` one line for each quote that decided what you recommend or gave up (its id or date, and how it is met). Under 900 words before that. No mention of who you are.
