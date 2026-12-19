# Grounding: what do theory and the best current research already say about this question?

The PI is about to open or change a research question (`question.md`: the question, the decision it serves, the facts
with their files). Before any experiment is chosen, establish what is already known. Read-only; no code runs; search
the web; your final message is the answer. Files here: `question.md`, `CHARTER.md`, `literature.md` (the papers in the
project's map that match the question, and the searches already made: do not search those ids again),
`derivations.jsonl` (the project's derivations, their assumptions and status), `directives.md` when present.

Do, in order:
1. **Theory**: the strongest mathematical or theoretical account that bears on the question (from the project's
   derivations or the literature): its statement, its assumptions, what it predicts here, where it stops applying.
2. **Current research**: the best and newest results on this question or its closest neighbours (search through
   today, newest first; open the method, comparison and limitations passages), with numbers and the setting they
   were measured in; the strongest rival result or account. Say which of them the map already held.
3. **Competing explanations**: for each account, what it predicts on the project's data in hand, and which existing
   number separates them.
4. **Implication**: what this rules out, what it makes the default (a method, a comparator, a setting), and the one
   uncertainty that is genuinely open for this project (the only thing an experiment should be spent on). A published
   result under different assumptions is a prior, not a proof: say which assumption differs.

End with two blocks: first
```grounding
theory: ["<derivation id or paper id>: statement | assumptions | prediction here"]
research: ["<paper id> (<month>): result with number and setting | in the map: yes/no"]
rival: "the strongest rival account or result and its prediction"
implication: "what is ruled out / made default"
open: "the one uncertainty left for this project"
frontier_change: "none | <the frontier row a new result changes>"
```
then the ```searches block (as prompts/literature_reader.md) with every paper you cite.
